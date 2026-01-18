package workers

import (
	"context"
	"log"
	"sync"
	"sync/atomic"
	"time"

	"github.com/qdrant-data-processor/embeddings"
	"github.com/qdrant-data-processor/models"
	"github.com/qdrant-data-processor/storage"
)

// Pool manages a pool of workers for parallel processing
type Pool struct {
	workerCount  int
	teiClient    *embeddings.TEIClient
	qdrantClient *storage.QdrantClient
	batchSize    int

	// Channels
	inputChan  chan models.ProcessingItem
	resultChan chan error

	// Stats
	processed int64
	failed    int64
	batches   int64
}

// NewPool creates a new worker pool
func NewPool(
	workerCount int,
	teiClient *embeddings.TEIClient,
	qdrantClient *storage.QdrantClient,
	batchSize int,
) *Pool {
	return &Pool{
		workerCount:  workerCount,
		teiClient:    teiClient,
		qdrantClient: qdrantClient,
		batchSize:    batchSize,
		inputChan:    make(chan models.ProcessingItem, batchSize*workerCount),
		resultChan:   make(chan error, workerCount),
	}
}

// InputChannel returns the input channel for sending items
func (p *Pool) InputChannel() chan<- models.ProcessingItem {
	return p.inputChan
}

// Start starts the worker pool
func (p *Pool) Start(ctx context.Context) {
	var wg sync.WaitGroup

	log.Printf("Starting %d workers with batch size %d", p.workerCount, p.batchSize)

	// Start workers
	for i := 0; i < p.workerCount; i++ {
		wg.Add(1)
		go func(workerID int) {
			defer wg.Done()
			p.worker(ctx, workerID)
		}(i)
	}

	// Wait for all workers and close result channel
	go func() {
		wg.Wait()
		close(p.resultChan)
	}()
}

// CloseInput closes the input channel to signal no more items
func (p *Pool) CloseInput() {
	close(p.inputChan)
}

// Results returns the error channel for monitoring
func (p *Pool) Results() <-chan error {
	return p.resultChan
}

// Stats returns processing statistics
func (p *Pool) Stats() (processed int64, failed int64) {
	return atomic.LoadInt64(&p.processed), atomic.LoadInt64(&p.failed)
}

// worker processes batches of items
func (p *Pool) worker(ctx context.Context, workerID int) {
	batch := make([]models.ProcessingItem, 0, p.batchSize)

	for {
		select {
		case <-ctx.Done():
			// Process remaining batch before exit
			if len(batch) > 0 {
				p.processBatch(ctx, batch, workerID)
			}
			return

		case item, ok := <-p.inputChan:
			if !ok {
				// Channel closed, process remaining batch
				if len(batch) > 0 {
					p.processBatch(ctx, batch, workerID)
				}
				return
			}

			batch = append(batch, item)

			// Process when batch is full
			if len(batch) >= p.batchSize {
				p.processBatch(ctx, batch, workerID)
				batch = make([]models.ProcessingItem, 0, p.batchSize)
			}
		}
	}
}

// processBatch handles embedding and upserting a batch
// Uses TEI for dense embeddings + Qdrant Cloud Inference for BM25
func (p *Pool) processBatch(ctx context.Context, batch []models.ProcessingItem, workerID int) {
	batchNum := atomic.AddInt64(&p.batches, 1)
	startTime := time.Now()

	// Extract texts for embedding
	texts := make([]string, len(batch))
	for i, item := range batch {
		texts[i] = item.FormattedText
	}

	// Get dense embeddings from TEI
	teiStart := time.Now()
	denseEmbeddings, err := p.teiClient.Embed(ctx, texts)
	teiDuration := time.Since(teiStart)

	if err != nil {
		atomic.AddInt64(&p.failed, int64(len(batch)))
		log.Printf("[Worker %d][Batch %d] TEI error after %v: %v", workerID, batchNum, teiDuration, err)
		p.resultChan <- err
		return
	}

	// Upsert to Qdrant with:
	// - Dense embeddings from TEI
	// - BM25 sparse vectors via Cloud Inference (handled by Qdrant)
	qdrantStart := time.Now()
	err = p.qdrantClient.UpsertBatchHybrid(ctx, batch, denseEmbeddings)
	qdrantDuration := time.Since(qdrantStart)

	if err != nil {
		atomic.AddInt64(&p.failed, int64(len(batch)))
		log.Printf("[Worker %d][Batch %d] Qdrant upsert error after %v: %v", workerID, batchNum, qdrantDuration, err)
		p.resultChan <- err
		return
	}

	processed := atomic.AddInt64(&p.processed, int64(len(batch)))
	totalDuration := time.Since(startTime)

	// Log progress every 10 batches
	if batchNum%10 == 0 {
		log.Printf("[Batch %d] Processed %d items total | TEI: %v, Qdrant: %v, Total: %v",
			batchNum, processed, teiDuration, qdrantDuration, totalDuration)
	}
}

