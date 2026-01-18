package config

import (
	"os"
	"strconv"
)

// Config holds all configuration for the data processor
type Config struct {
	// TEI Configuration (for dense embeddings)
	TEIEndpoint string
	BatchSize   int

	// Qdrant Configuration
	QdrantHost     string
	QdrantPort     int
	QdrantAPIKey   string
	QdrantUseTLS   bool
	CollectionName string

	// Worker Configuration
	WorkerCount int

	// Data Configuration
	DatasetPath string

	// Vector Names
	DenseVectorName  string
	SparseVectorName string

	// Models
	DenseModel  string // Used by TEI
	SparseModel string // Used by Qdrant Cloud Inference for BM25
}

// LoadConfig loads configuration from environment variables with defaults
func LoadConfig() *Config {
	return &Config{
		// TEI Configuration (for dense embeddings)
		TEIEndpoint: getEnv("TEI_ENDPOINT", "http://tei:80"),
		BatchSize:   getEnvInt("BATCH_SIZE", 64), // Larger batch for CUDA

		// Qdrant Configuration
		QdrantHost:     getEnv("QDRANT_HOST", "localhost"),
		QdrantPort:     getEnvInt("QDRANT_PORT", 6334),
		QdrantAPIKey:   getEnv("QDRANT_API_KEY", ""),
		QdrantUseTLS:   getEnvBool("QDRANT_USE_TLS", false),
		CollectionName: getEnv("COLLECTION_NAME", "products"),

		// Worker Configuration
		WorkerCount: getEnvInt("WORKER_COUNT", 10),

		// Data Configuration
		DatasetPath: getEnv("DATASET_PATH", "./dataset"),

		// Vector Names (as per user requirement)
		DenseVectorName:  "embeddinggemma",
		SparseVectorName: "bm25",

		// Models
		DenseModel:  getEnv("DENSE_MODEL", "google/embedding-gemma-300m"),
		SparseModel: getEnv("SPARSE_MODEL", "Qdrant/bm25"),
	}
}

func getEnv(key, defaultValue string) string {
	if value := os.Getenv(key); value != "" {
		return value
	}
	return defaultValue
}

func getEnvInt(key string, defaultValue int) int {
	if value := os.Getenv(key); value != "" {
		if intValue, err := strconv.Atoi(value); err == nil {
			return intValue
		}
	}
	return defaultValue
}

func getEnvBool(key string, defaultValue bool) bool {
	if value := os.Getenv(key); value != "" {
		if boolValue, err := strconv.ParseBool(value); err == nil {
			return boolValue
		}
	}
	return defaultValue
}
