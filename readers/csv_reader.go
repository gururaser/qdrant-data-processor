package readers

import (
	"encoding/csv"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/qdrant-data-processor/models"
)

// CSVReader reads products and categories from CSV files
type CSVReader struct {
	datasetPath string
	categories  map[int]string
}

// NewCSVReader creates a new CSV reader
func NewCSVReader(datasetPath string) *CSVReader {
	return &CSVReader{
		datasetPath: datasetPath,
		categories:  make(map[int]string),
	}
}

// LoadCategories loads categories from the categories CSV file
func (r *CSVReader) LoadCategories() error {
	filePath := filepath.Join(r.datasetPath, "amazon_categories.csv")
	file, err := os.Open(filePath)
	if err != nil {
		return fmt.Errorf("failed to open categories file: %w", err)
	}
	defer file.Close()

	reader := csv.NewReader(file)

	// Read header
	header, err := reader.Read()
	if err != nil {
		return fmt.Errorf("failed to read CSV header: %w", err)
	}

	// Find column indices
	idIdx := -1
	nameIdx := -1
	for i, col := range header {
		switch strings.ToLower(strings.TrimSpace(col)) {
		case "id":
			idIdx = i
		case "category_name":
			nameIdx = i
		}
	}

	if idIdx == -1 || nameIdx == -1 {
		return fmt.Errorf("required columns not found in categories CSV")
	}

	// Read all categories
	for {
		record, err := reader.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			return fmt.Errorf("failed to read category record: %w", err)
		}

		id, err := strconv.Atoi(record[idIdx])
		if err != nil {
			continue // Skip invalid records
		}

		r.categories[id] = record[nameIdx]
	}

	return nil
}

// GetCategoryName returns the category name for a given ID
func (r *CSVReader) GetCategoryName(categoryID int) string {
	if name, ok := r.categories[categoryID]; ok {
		return name
	}
	return ""
}

// StreamProducts streams products from the products CSV file
func (r *CSVReader) StreamProducts(productChan chan<- models.Product, errChan chan<- error) {
	defer close(productChan)

	filePath := filepath.Join(r.datasetPath, "amazon_products.csv")
	file, err := os.Open(filePath)
	if err != nil {
		errChan <- fmt.Errorf("failed to open products file: %w", err)
		return
	}
	defer file.Close()

	reader := csv.NewReader(file)
	reader.LazyQuotes = true // Handle quotes in fields
	reader.FieldsPerRecord = -1 // Allow variable fields

	// Read header
	header, err := reader.Read()
	if err != nil {
		errChan <- fmt.Errorf("failed to read CSV header: %w", err)
		return
	}

	// Build column index map
	colIdx := make(map[string]int)
	for i, col := range header {
		colIdx[strings.ToLower(strings.TrimSpace(col))] = i
	}

	// Verify required columns exist
	requiredCols := []string{"asin", "title", "category_id"}
	for _, col := range requiredCols {
		if _, ok := colIdx[col]; !ok {
			errChan <- fmt.Errorf("required column %s not found", col)
			return
		}
	}

	lineNum := 1
	for {
		record, err := reader.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			// Log error but continue processing
			lineNum++
			continue
		}
		lineNum++

		product, err := r.parseProduct(record, colIdx)
		if err != nil {
			continue // Skip invalid records
		}

		// Enrich with category name
		product.CategoryName = r.GetCategoryName(product.CategoryID)

		productChan <- product
	}
}

// parseProduct parses a CSV record into a Product
func (r *CSVReader) parseProduct(record []string, colIdx map[string]int) (models.Product, error) {
	product := models.Product{}

	// Helper to safely get field
	getField := func(name string) string {
		if idx, ok := colIdx[name]; ok && idx < len(record) {
			return strings.TrimSpace(record[idx])
		}
		return ""
	}

	// Parse required fields
	product.ASIN = getField("asin")
	if product.ASIN == "" {
		return product, fmt.Errorf("missing ASIN")
	}

	product.Title = getField("title")
	product.ImgURL = getField("imgurl")
	product.ProductURL = getField("producturl")

	// Parse numeric fields
	if stars := getField("stars"); stars != "" {
		if val, err := strconv.ParseFloat(stars, 64); err == nil {
			product.Stars = val
		}
	}

	if reviews := getField("reviews"); reviews != "" {
		if val, err := strconv.Atoi(reviews); err == nil {
			product.Reviews = val
		}
	}

	if price := getField("price"); price != "" {
		if val, err := strconv.ParseFloat(price, 64); err == nil {
			product.Price = val
		}
	}

	if listPrice := getField("listprice"); listPrice != "" {
		if val, err := strconv.ParseFloat(listPrice, 64); err == nil {
			product.ListPrice = val
		}
	}

	if categoryID := getField("category_id"); categoryID != "" {
		if val, err := strconv.Atoi(categoryID); err == nil {
			product.CategoryID = val
		}
	}

	if isBestSeller := getField("isbestseller"); isBestSeller != "" {
		product.IsBestSeller = strings.ToLower(isBestSeller) == "true"
	}

	if boughtInLastMonth := getField("boughtinlastmonth"); boughtInLastMonth != "" {
		if val, err := strconv.Atoi(boughtInLastMonth); err == nil {
			product.BoughtInLastMonth = val
		}
	}

	return product, nil
}

// ScanCSVFiles finds all CSV files in the dataset directory
func ScanCSVFiles(datasetPath string) ([]string, error) {
	var files []string

	entries, err := os.ReadDir(datasetPath)
	if err != nil {
		return nil, fmt.Errorf("failed to read dataset directory: %w", err)
	}

	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		if strings.HasSuffix(strings.ToLower(entry.Name()), ".csv") {
			files = append(files, filepath.Join(datasetPath, entry.Name()))
		}
	}

	return files, nil
}
