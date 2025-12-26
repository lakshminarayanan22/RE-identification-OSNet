import os
import cv2
import numpy as np
import torch
import torchreid
from torchvision import transforms
from PIL import Image
import json
import base64
import time

from yolo_detection import YOLODetector
from person_tracker import DeepSORTTracker
from video_embeddings import RobustEmbeddingManager
from video_embeddings import ReIDVerifier
# reid_system.py
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ReIDSystem:
    def __init__(self, gallery_path='gallery_embeddings.json'):
        self.verifier = ReIDVerifier(similarity_threshold=0.6)
        self.embedding_manager = RobustEmbeddingManager(
            gallery_path=gallery_path,
            max_embeddings_per_person=5,
            threshold=0.6
        )
    
    def add_person(self, image, identity=None):
        """Add a new person to the gallery or update existing identity if person already exists"""
        # First, check if this person already exists in the gallery
        probe_embedding = self.embedding_manager.extract_embedding(image)
        gallery_embeddings, gallery_identities = self.embedding_manager.get_all_embeddings()
        
        if gallery_embeddings.size > 0:  # Check if gallery is not empty
            # Verify identity using the verifier
            existing_identity, confidence = self.verifier.verify_identity_robust(
                probe_embedding, gallery_embeddings, gallery_identities
            )
            
            # If the person is already known with high confidence, add the embedding to the existing identity
            if existing_identity != "unknown":
                assigned_identity = self.embedding_manager.add_embedding(probe_embedding, existing_identity)
                self.embedding_manager.save_gallery()
                logger.info(f"Adding embedding to existing identity: {existing_identity} (confidence: {confidence:.2f})")
                return existing_identity
        
        # If person is unknown or gallery is empty, add with new identity
        assigned_identity = self.embedding_manager.add_embedding(probe_embedding, identity)
        self.embedding_manager.save_gallery()
        logger.info(f"Creating new identity: {assigned_identity}")
        return assigned_identity
    
    def identify(self, image):
        """Identify a person in the image"""
        # Get all embeddings from gallery
        gallery_embeddings, gallery_identities = self.embedding_manager.get_all_embeddings()
        
        # Extract embedding from probe image
        probe_embedding = self.embedding_manager.extract_embedding(image)
        
        # Verify identity using the updated verifier
        identity, confidence = self.verifier.verify_identity_robust(
            probe_embedding, gallery_embeddings, gallery_identities
        )
        
        return {
            'identity': identity,
            'confidence': confidence,
            'is_known': identity != "unknown"
        }
    
    def update_gallery(self):
        """Save current gallery state"""
        self.embedding_manager.save_gallery()