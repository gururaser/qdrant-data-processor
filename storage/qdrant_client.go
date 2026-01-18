package storage

import (
	"context"
	"fmt"
	"log"

	"github.com/qdrant/go-client/qdrant"
	"github.com/qdrant-data-processor/config"
	"github.com/qdrant-data-processor/models"
)

// QdrantClient handles communication with Qdrant
type QdrantClient struct {
	client           *qdrant.Client
	collectionName   string
	denseVectorName  string
	sparseVectorName string
	denseModel       string
	sparseModel      string
}

// NewQdrantClient creates a new Qdrant client
func NewQdrantClient(cfg *config.Config) (*QdrantClient, error) {
	client, err := qdrant.NewClient(&qdrant.Config{
		Host:   cfg.QdrantHost,
		Port:   cfg.QdrantPort,
		APIKey: cfg.QdrantAPIKey,
		UseTLS: cfg.QdrantUseTLS,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create Qdrant client: %w", err)
	}

	return &QdrantClient{
		client:           client,
		collectionName:   cfg.CollectionName,
		denseVectorName:  cfg.DenseVectorName,
		sparseVectorName: cfg.SparseVectorName,
		denseModel:       cfg.DenseModel,
		sparseModel:      cfg.SparseModel,
	}, nil
}

// Close closes the Qdrant client connection
func (c *QdrantClient) Close() error {
	return c.client.Close()
}

// CreateCollection creates the collection with proper vector configuration
// Optimizations:
// - FLOAT16 datatype for reduced memory
// - 1.5-bit binary quantization for fast search
// - Original vectors stored on disk
func (c *QdrantClient) CreateCollection(ctx context.Context, vectorSize uint64) error {
	// Check if collection exists
	collections, err := c.client.ListCollections(ctx)
	if err != nil {
		return fmt.Errorf("failed to list collections: %w", err)
	}

	for _, col := range collections {
		if col == c.collectionName {
			log.Printf("Collection %s already exists", c.collectionName)
			return nil
		}
	}

	// Helper for bool pointer
	boolPtr := func(b bool) *bool { return &b }

	// Create collection with optimized vector configuration
	err = c.client.CreateCollection(ctx, &qdrant.CreateCollection{
		CollectionName: c.collectionName,
		VectorsConfig: qdrant.NewVectorsConfigMap(
			map[string]*qdrant.VectorParams{
				c.denseVectorName: {
					Size:     vectorSize,
					Distance: qdrant.Distance_Cosine,
					// Store as FLOAT16 for reduced memory
					Datatype: qdrant.Datatype_Float16.Enum(),
					// Store original vectors on disk
					OnDisk: boolPtr(true),
					// 1.5-bit binary quantization
					QuantizationConfig: &qdrant.QuantizationConfig{
						Quantization: &qdrant.QuantizationConfig_Binary{
							Binary: &qdrant.BinaryQuantization{
								AlwaysRam: boolPtr(true), // Keep quantized vectors in RAM for speed
								Encoding:  qdrant.BinaryQuantizationEncoding_OneAndHalfBits.Enum(),
							},
						},
					},
				},
			}),
		SparseVectorsConfig: qdrant.NewSparseVectorsConfig(
			map[string]*qdrant.SparseVectorParams{
				c.sparseVectorName: {
					Modifier: qdrant.Modifier_Idf.Enum(), // Enable IDF for BM25
				},
			},
		),
		// Store payloads on disk for memory efficiency
		OnDiskPayload: boolPtr(true),
		// Optimization: Set M=0 during ingestion to disable HNSW indexing
		// We will update it to 16 after ingestion is complete
		HnswConfig: &qdrant.HnswConfigDiff{
			M: toUint64Ptr(0),
		},
	})
	if err != nil {
		return fmt.Errorf("failed to create collection: %w", err)
	}

	log.Printf("Created collection %s with optimizations:", c.collectionName)
	log.Printf("  - Dense vectors: FLOAT16, on-disk storage")
	log.Printf("  - Quantization: 1.5-bit binary (always in RAM)")
	log.Printf("  - HNSW: M=0 (indexing disabled during ingestion)")
	log.Printf("  - Sparse vectors: BM25 with IDF")
	return nil
}

// UpdateHnswConfig updates the HNSW configuration after ingestion
func (c *QdrantClient) UpdateHnswConfig(ctx context.Context, m uint64) error {
	err := c.client.UpdateCollection(ctx, &qdrant.UpdateCollection{
		CollectionName: c.collectionName,
		HnswConfig: &qdrant.HnswConfigDiff{
			M: toUint64Ptr(m),
		},
	})
	if err != nil {
		return fmt.Errorf("failed to update HNSW config: %w", err)
	}
	return nil
}

// Helper to convert int to uint64 pointer
func toUint64Ptr(i uint64) *uint64 {
	return &i
}



// CreatePayloadIndexes creates indexes for payload fields
func (c *QdrantClient) CreatePayloadIndexes(ctx context.Context) error {
	// Define indexes for frequently filtered/sorted fields
	indexes := []struct {
		field     string
		fieldType qdrant.FieldType
	}{
		{"category_id", qdrant.FieldType_FieldTypeInteger},
		{"category_name", qdrant.FieldType_FieldTypeKeyword},
		{"stars", qdrant.FieldType_FieldTypeFloat},
		{"price", qdrant.FieldType_FieldTypeFloat},
		{"is_best_seller", qdrant.FieldType_FieldTypeBool},
		{"bought_in_last_month", qdrant.FieldType_FieldTypeInteger},
		{"reviews", qdrant.FieldType_FieldTypeInteger},
	}

	for _, idx := range indexes {
		_, err := c.client.CreateFieldIndex(ctx, &qdrant.CreateFieldIndexCollection{
			CollectionName: c.collectionName,
			FieldName:      idx.field,
			FieldType:      &idx.fieldType,
		})
		if err != nil {
			// Log but continue - index might already exist
			log.Printf("Warning: Failed to create index for %s: %v", idx.field, err)
		} else {
			log.Printf("Created index for field: %s", idx.field)
		}
	}

	return nil
}

// UpsertBatchHybrid upserts a batch using:
// - Pre-computed dense embeddings from TEI
// - Server-side BM25 sparse vectors via Document type
func (c *QdrantClient) UpsertBatchHybrid(ctx context.Context, items []models.ProcessingItem, denseEmbeddings [][]float32) error {
	if len(items) == 0 {
		return nil
	}

	points := make([]*qdrant.PointStruct, len(items))

	for i, item := range items {
		// Convert payload to Qdrant format
		payload := make(map[string]*qdrant.Value)
		for key, val := range item.Payload {
			payload[key] = toQdrantValue(val)
		}

		// Create point with:
		// - Dense vector: pre-computed from TEI
		// - Sparse vector: via Qdrant server-side BM25 (Document type)
		point := &qdrant.PointStruct{
			Id:      qdrant.NewID(item.ID),
			Payload: payload,
			Vectors: qdrant.NewVectorsMap(map[string]*qdrant.Vector{
				// Dense vector from TEI
				c.denseVectorName: qdrant.NewVectorDense(denseEmbeddings[i]),
				// BM25 sparse vector - server-side conversion
				c.sparseVectorName: qdrant.NewVectorDocument(&qdrant.Document{
					Text:  item.FormattedText,
					Model: c.sparseModel,
				}),
			}),
		}

		points[i] = point
	}

	_, err := c.client.Upsert(ctx, &qdrant.UpsertPoints{
		CollectionName: c.collectionName,
		Points:         points,
	})
	if err != nil {
		return fmt.Errorf("failed to upsert batch: %w", err)
	}

	return nil
}

// UpsertBatch upserts a batch of items with pre-computed dense embeddings only
// Use this when not using cloud inference for BM25
func (c *QdrantClient) UpsertBatch(ctx context.Context, batchResult models.BatchResult) error {
	if len(batchResult.Items) == 0 {
		return nil
	}

	points := make([]*qdrant.PointStruct, len(batchResult.Items))

	for i, item := range batchResult.Items {
		// Convert payload to Qdrant format
		payload := make(map[string]*qdrant.Value)
		for key, val := range item.Payload {
			payload[key] = toQdrantValue(val)
		}

		// Create point with pre-computed dense vectors only
		point := &qdrant.PointStruct{
			Id:      qdrant.NewID(item.ID),
			Payload: payload,
			Vectors: &qdrant.Vectors{
				VectorsOptions: &qdrant.Vectors_Vectors{
					Vectors: &qdrant.NamedVectors{
						Vectors: map[string]*qdrant.Vector{
							c.denseVectorName: qdrant.NewVectorDense(batchResult.Embeddings[i]),
						},
					},
				},
			},
		}

		points[i] = point
	}

	_, err := c.client.Upsert(ctx, &qdrant.UpsertPoints{
		CollectionName: c.collectionName,
		Points:         points,
	})
	if err != nil {
		return fmt.Errorf("failed to upsert batch: %w", err)
	}

	return nil
}

// GetCollectionInfo returns information about the collection
func (c *QdrantClient) GetCollectionInfo(ctx context.Context) (*qdrant.CollectionInfo, error) {
	return c.client.GetCollectionInfo(ctx, c.collectionName)
}

// toQdrantValue converts a Go value to Qdrant Value
func toQdrantValue(val interface{}) *qdrant.Value {
	switch v := val.(type) {
	case string:
		return &qdrant.Value{
			Kind: &qdrant.Value_StringValue{StringValue: v},
		}
	case int:
		return &qdrant.Value{
			Kind: &qdrant.Value_IntegerValue{IntegerValue: int64(v)},
		}
	case int64:
		return &qdrant.Value{
			Kind: &qdrant.Value_IntegerValue{IntegerValue: v},
		}
	case float64:
		return &qdrant.Value{
			Kind: &qdrant.Value_DoubleValue{DoubleValue: v},
		}
	case float32:
		return &qdrant.Value{
			Kind: &qdrant.Value_DoubleValue{DoubleValue: float64(v)},
		}
	case bool:
		return &qdrant.Value{
			Kind: &qdrant.Value_BoolValue{BoolValue: v},
		}
	default:
		return &qdrant.Value{
			Kind: &qdrant.Value_StringValue{StringValue: fmt.Sprintf("%v", v)},
		}
	}
}
