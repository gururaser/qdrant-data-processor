package models

// Product represents a product from the dataset
type Product struct {
	ASIN              string  `json:"asin"`
	Title             string  `json:"title"`
	ImgURL            string  `json:"imgUrl"`
	ProductURL        string  `json:"productURL"`
	Stars             float64 `json:"stars"`
	Reviews           int     `json:"reviews"`
	Price             float64 `json:"price"`
	ListPrice         float64 `json:"listPrice"`
	CategoryID        int     `json:"category_id"`
	IsBestSeller      bool    `json:"isBestSeller"`
	BoughtInLastMonth int     `json:"boughtInLastMonth"`
	// Enriched fields
	CategoryName string `json:"category_name,omitempty"`
}

// Category represents a category from the dataset
type Category struct {
	ID   int    `json:"id"`
	Name string `json:"category_name"`
}

// ProcessingItem represents an item ready for embedding
type ProcessingItem struct {
	ID            string            // Unique identifier (ASIN)
	FormattedText string            // Text formatted for embedding
	Payload       map[string]interface{}
}

// EmbeddingRequest represents a batch request for TEI
type EmbeddingRequest struct {
	Inputs      []string `json:"inputs"`
	TruncateDim int      `json:"truncate_dim,omitempty"` // MRL dimension reduction
}

// EmbeddingResponse represents the response from TEI
type EmbeddingResponse [][]float32

// BatchResult contains items with their embeddings
type BatchResult struct {
	Items      []ProcessingItem
	Embeddings [][]float32
}
