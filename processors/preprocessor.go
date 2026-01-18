package processors

import (
	"strings"

	"github.com/google/uuid"
	"github.com/qdrant-data-processor/models"
)

// Preprocessor handles text preprocessing and formatting
type Preprocessor struct{}

// NewPreprocessor creates a new preprocessor
func NewPreprocessor() *Preprocessor {
	return &Preprocessor{}
}

// FormatForEmbedding formats a product using EmbeddingGemma Document-Style prompt
// Format: title: {product_name} | text: {product_description_or_category}
// If title is not available: title: none | text: {content}
func (p *Preprocessor) FormatForEmbedding(product models.Product) string {
	// Convert to lowercase as per requirements
	title := strings.ToLower(strings.TrimSpace(product.Title))
	category := strings.ToLower(strings.TrimSpace(product.CategoryName))

	// Build the formatted text
	var builder strings.Builder

	if title != "" {
		builder.WriteString("title: ")
		builder.WriteString(title)
		builder.WriteString(" | text: ")
	} else {
		builder.WriteString("title: none | text: ")
	}

	// Use category as the text content (or title if category is empty)
	if category != "" {
		builder.WriteString(category)
	} else if title != "" {
		builder.WriteString(title)
	} else {
		// Fallback to a generic description if both are empty
		builder.WriteString("product")
	}

	return builder.String()
}

// ProductToProcessingItem converts a product to a processing item
func (p *Preprocessor) ProductToProcessingItem(product models.Product) models.ProcessingItem {
	formattedText := p.FormatForEmbedding(product)

	// Generate UUID for point ID (Qdrant requires valid UUID)
	pointID := uuid.New().String()

	// Build payload with all metadata (ASIN stored in payload)
	payload := map[string]interface{}{
		"asin":                product.ASIN,
		"title":               product.Title,
		"img_url":             product.ImgURL,
		"product_url":         product.ProductURL,
		"stars":               product.Stars,
		"reviews":             product.Reviews,
		"price":               product.Price,
		"list_price":          product.ListPrice,
		"category_id":         product.CategoryID,
		"category_name":       product.CategoryName,
		"is_best_seller":      product.IsBestSeller,
		"bought_in_last_month": product.BoughtInLastMonth,
		// Store the formatted text for reference
		"embedding_text":      formattedText,
	}

	return models.ProcessingItem{
		ID:            pointID,
		FormattedText: formattedText,
		Payload:       payload,
	}
}
