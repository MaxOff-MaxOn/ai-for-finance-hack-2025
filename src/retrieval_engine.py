import logging
import pandas as pd
import numpy as np
import faiss
from typing import List, Dict, Any, Optional
import ast

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class RetrievalEngine:
    """FAISS-based retrieval engine for semantic search."""
    
    def __init__(
        self,
        embeddings_file: str,
        metric: str = "L2",
        normalize: bool = True
    ):
        """
        Initialize retrieval engine.
        
        Args:
            embeddings_file: Path to CSV file with chunks and embeddings
            metric: Distance metric - "L2" (Euclidean) or "IP" (Inner Product)
            normalize: Whether to normalize embeddings (useful for cosine similarity via IP)
        """
        self.embeddings_file = embeddings_file
        self.metric = metric.upper()
        self.normalize = normalize
        
        if self.metric not in ["L2", "IP"]:
            raise ValueError(f"Metric must be 'L2' or 'IP', got {metric}")
        
        logger.info(f"Loading embeddings from {embeddings_file}")
        self._load_data()
        logger.info(f"Loaded {len(self.chunks_df)} chunks")
        
        logger.info(f"Building FAISS index with metric={self.metric}, normalize={self.normalize}")
        self._build_index()
        logger.info("FAISS index built successfully")
    
    def _load_data(self):
        """Load chunks and embeddings from CSV."""
        self.chunks_df = pd.read_csv(self.embeddings_file)
        
        # Parse embeddings from string representation
        embeddings_list = []
        valid_indices = []
        
        for idx, row in self.chunks_df.iterrows():
            embedding_str = row['embedding']
            if pd.notna(embedding_str):
                try:
                    # Try to parse as list string
                    if isinstance(embedding_str, str):
                        embedding = ast.literal_eval(embedding_str)
                    else:
                        embedding = embedding_str
                    
                    if embedding is not None:
                        embeddings_list.append(np.array(embedding, dtype=np.float32))
                        valid_indices.append(idx)
                except Exception as e:
                    logger.warning(f"Failed to parse embedding for chunk {row.get('chunk_id', idx)}: {e}")
                    continue
        
        if not embeddings_list:
            raise ValueError("No valid embeddings found in the file")
        
        self.embeddings = np.vstack(embeddings_list)
        self.chunks_df = self.chunks_df.iloc[valid_indices].reset_index(drop=True)
        
        logger.info(f"Loaded {len(self.embeddings)} valid embeddings of dimension {self.embeddings.shape[1]}")
    
    def _build_index(self):
        """Build FAISS index."""
        dimension = self.embeddings.shape[1]
        
        # Normalize embeddings if requested (for cosine similarity via IP)
        if self.normalize:
            faiss.normalize_L2(self.embeddings)
        
        # Choose metric type
        if self.metric == "L2":
            metric_type = faiss.METRIC_L2
        else:  # IP
            metric_type = faiss.METRIC_INNER_PRODUCT
        
        # Build index (Flat index for exact search)
        self.index = faiss.IndexFlat(dimension, metric_type)
        self.index.add(self.embeddings)
        
        logger.info(f"Index built with {self.index.ntotal} vectors")
    
    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
        return_distances: bool = False,
        filter_ids: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar chunks.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            return_distances: Whether to return similarity distances
            filter_ids: Optional list of chunk_ids to filter results
            
        Returns:
            List of dictionaries with chunk information and optionally distances
        """
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        query_embedding = query_embedding.astype(np.float32)
        
        # Normalize query if embeddings are normalized
        if self.normalize:
            faiss.normalize_L2(query_embedding)
        
        # Adjust k to not exceed available vectors
        k = min(k, self.index.ntotal)
        
        # Search
        distances, indices = self.index.search(query_embedding, k)
        
        # Prepare results
        results = []
        for i, idx in enumerate(indices[0]):
            if idx == -1:  # FAISS returns -1 for invalid indices
                continue
            
            chunk_data = self.chunks_df.iloc[idx].to_dict()
            
            result = {
                'chunk_id': chunk_data.get('chunk_id'),
                'original_id': chunk_data.get('original_id'),
                'text': chunk_data.get('text'),
                'annotation': chunk_data.get('annotation'),
                'tags': chunk_data.get('tags'),
                'chunk_index': chunk_data.get('chunk_index'),
                'chunk_count': chunk_data.get('chunk_count'),
            }
            
            if return_distances:
                # For L2: lower is better, for IP: higher is better
                if self.metric == "L2":
                    result['distance'] = float(distances[0][i])
                    result['similarity'] = 1 / (1 + float(distances[0][i]))  # Convert to similarity
                else:  # IP
                    result['distance'] = float(distances[0][i])
                    result['similarity'] = float(distances[0][i])  # Already similarity for normalized
        
            # Apply filter if provided
            if filter_ids is None or result['chunk_id'] in filter_ids:
                results.append(result)
        
        return results
    
    def search_by_text(
        self,
        query_text: str,
        embedding_client,
        k: int = 5,
        return_distances: bool = False,
        filter_ids: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search using query text (automatically gets embedding).
        
        Args:
            query_text: Query text string
            embedding_client: EmbeddingClient instance
            k: Number of results to return
            return_distances: Whether to return similarity distances
            filter_ids: Optional list of chunk_ids to filter results
            
        Returns:
            List of dictionaries with chunk information and optionally distances
        """
        logger.info(f"Getting embedding for query: {query_text[:50]}...")
        query_embedding = np.array(embedding_client.get_embedding(query_text), dtype=np.float32)
        
        return self.search(
            query_embedding=query_embedding,
            k=k,
            return_distances=return_distances,
            filter_ids=filter_ids
        )

