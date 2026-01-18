package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/qdrant-data-processor/config"
	"github.com/qdrant-data-processor/embeddings"
	"github.com/qdrant-data-processor/models"
	"github.com/qdrant-data-processor/processors"
	"github.com/qdrant-data-processor/readers"
	"github.com/qdrant-data-processor/storage"
	"github.com/qdrant-data-processor/workers"
)

// EmbeddingGemma-300m produces 512-dimensional vectors
const VectorSize = 512

func main() {
	// Parse CLI flags
	configPath := flag.String("config", "", "Path to config file (optional)")
	flag.Parse()

	if *configPath != "" {
		log.Printf("Config file: %s (not implemented, using env vars)", *configPath)
	}

	// Load configuration
	cfg := config.LoadConfig()
	log.Printf("Configuration loaded:")
	log.Printf("  TEI Endpoint: %s", cfg.TEIEndpoint)
	log.Printf("  Qdrant Host: %s:%d", cfg.QdrantHost, cfg.QdrantPort)
	log.Printf("  Collection: %s", cfg.CollectionName)
	log.Printf("  Dense Model (TEI): %s", cfg.DenseModel)
	log.Printf("  Sparse Model (Cloud Inference): %s", cfg.SparseModel)
	log.Printf("  Batch Size: %d", cfg.BatchSize)
	log.Printf("  Workers: %d", cfg.WorkerCount)
	log.Printf("  Dataset Path: %s", cfg.DatasetPath)

	// Setup context with cancellation
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	// Handle shutdown signals
	sigChan := make(chan os.Signal, 1)
	signal.Notify(sigChan, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-sigChan
		log.Println("Shutdown signal received, stopping...")
		cancel()
	}()

	// Initialize components
	if err := run(ctx, cfg); err != nil {
		log.Fatalf("Error: %v", err)
	}

	log.Println("Processing completed successfully")
}

func run(ctx context.Context, cfg *config.Config) error {
	startTime := time.Now()

	// Initialize TEI client for dense embeddings with MRL dimension reduction
	// Uses OpenAI-compatible API at /v1/embeddings
	teiClient := embeddings.NewTEIClient(cfg.TEIEndpoint, cfg.BatchSize, VectorSize, cfg.DenseModel)

	// Wait for TEI to be ready (model download may take time)
	log.Println("Waiting for TEI service...")
	if err := waitForTEI(ctx, teiClient); err != nil {
		return err
	}
	log.Println("TEI service is ready")

	// Initialize Qdrant client with retry
	log.Println("Waiting for Qdrant service...")
	qdrantClient, err := waitForQdrant(ctx, cfg)
	if err != nil {
		return err
	}
	defer qdrantClient.Close()
	log.Println("Qdrant service is ready")

	// Create collection
	log.Println("Creating collection...")
	if err := qdrantClient.CreateCollection(ctx, VectorSize); err != nil {
		return err
	}

	// Create payload indexes
	log.Println("Creating payload indexes...")
	if err := qdrantClient.CreatePayloadIndexes(ctx); err != nil {
		log.Printf("Warning: Failed to create some indexes: %v", err)
	}

	// Initialize CSV reader
	csvReader := readers.NewCSVReader(cfg.DatasetPath)

	// Load categories first
	log.Println("Loading categories...")
	if err := csvReader.LoadCategories(); err != nil {
		return err
	}

	// Initialize preprocessor
	preprocessor := processors.NewPreprocessor()

	// Initialize worker pool
	// Uses TEI for dense embeddings + Qdrant Cloud Inference for BM25
	pool := workers.NewPool(cfg.WorkerCount, teiClient, qdrantClient, cfg.BatchSize)
	pool.Start(ctx)

	// Start streaming products
	productChan := make(chan models.Product, cfg.BatchSize*2)
	errChan := make(chan error, 1)

	go csvReader.StreamProducts(productChan, errChan)

	// Process products
	log.Println("Starting data ingestion...")
	log.Println("  Dense embeddings: TEI")
	log.Println("  Sparse embeddings: Qdrant Cloud Inference (BM25)")
	processedCount := 0
	logInterval := 10000

	for {
		select {
		case <-ctx.Done():
			pool.CloseInput()
			return ctx.Err()

		case err := <-errChan:
			if err != nil {
				log.Printf("Error reading products: %v", err)
			}

		case product, ok := <-productChan:
			if !ok {
				// Channel closed, no more products
				pool.CloseInput()

				// Wait for pool to finish
				for err := range pool.Results() {
					if err != nil {
						log.Printf("Worker error: %v", err)
					}
				}

				processed, failed := pool.Stats()
				elapsed := time.Since(startTime)
				log.Printf("Processing completed in %v", elapsed)
				log.Printf("Processed: %d, Failed: %d", processed, failed)
				log.Printf("Rate: %.2f items/sec", float64(processed)/elapsed.Seconds())

				// Optimization: Enable HNSW indexing after ingestion
				log.Println("Enabling HNSW indexing (setting M=16)...")
				// M=16 is standard for good recall/performance trade-off
				if err := qdrantClient.UpdateHnswConfig(ctx, 16); err != nil {
					log.Printf("Error updating HNSW config: %v", err)
					return err
				}
				log.Println("HNSW indexing enabled")

				return nil
			}

			// Preprocess and send to worker pool
			item := preprocessor.ProductToProcessingItem(product)
			pool.InputChannel() <- item

			processedCount++
			if processedCount%logInterval == 0 {
				log.Printf("Queued %d products for processing...", processedCount)
			}
		}
	}
}

// waitForTEI waits for the TEI service to be available
func waitForTEI(ctx context.Context, client *embeddings.TEIClient) error {
	maxRetries := 120 // Wait up to 10 minutes (120 * 5 seconds) for model download
	for i := 0; i < maxRetries; i++ {
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
		}

		if err := client.HealthCheck(ctx); err == nil {
			return nil
		}

		log.Printf("TEI not ready, retrying in 5 seconds... (%d/%d)", i+1, maxRetries)
		time.Sleep(5 * time.Second)
	}

	return fmt.Errorf("TEI service not available after %d retries", maxRetries)
}

// waitForQdrant waits for the Qdrant service to be available
func waitForQdrant(ctx context.Context, cfg *config.Config) (*storage.QdrantClient, error) {
	maxRetries := 60 // Wait up to 5 minutes (60 * 5 seconds)
	var lastErr error

	for i := 0; i < maxRetries; i++ {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		default:
		}

		client, err := storage.NewQdrantClient(cfg)
		if err == nil {
			// Try to list collections to verify connection
			_, listErr := client.GetCollectionInfo(ctx)
			if listErr == nil || listErr.Error() != "" {
				// Connection works (error might just be "collection not found" which is fine)
				return client, nil
			}
			client.Close()
			lastErr = listErr
		} else {
			lastErr = err
		}

		log.Printf("Qdrant not ready, retrying in 5 seconds... (%d/%d)", i+1, maxRetries)
		time.Sleep(5 * time.Second)
	}

	return nil, fmt.Errorf("Qdrant service not available after %d retries: %v", maxRetries, lastErr)
}

