# person_tracker.py
from deep_sort_realtime.deepsort_tracker import DeepSort


class DeepSORTTracker:
    def __init__(self, max_age=70, n_init=3, nn_budget=100, max_cosine_distance=0.4):
        """
        Parameters:
        - max_age: Maximum number of frames to keep a track alive without detection
        - n_init: Number of consecutive frames required to confirm a track
        - nn_budget: Maximum samples to store per class for appearance descriptor
        - max_cosine_distance: Maximum distance for appearance feature matching
        """
        self.tracker = DeepSort(
            max_age=max_age,
            n_init=n_init,
            nn_budget=nn_budget,
            max_cosine_distance=max_cosine_distance,
            override_track_class=None
        )

    def update(self, detections, frame):
        # Convert detections to format expected by DeepSORT
        dets = []
        for det in detections:
            if len(det) == 5:  # [x1, y1, x2, y2, conf]
                x1, y1, x2, y2, conf = det
                # Convert to [x, y, w, h] format
                w = x2 - x1
                h = y2 - y1
                dets.append([[x1, y1, w, h], conf])
            elif len(det) == 4:  # [x1, y1, x2, y2] without confidence
                x1, y1, x2, y2 = det
                conf = 0.5  # Default confidence
                w = x2 - x1
                h = y2 - y1
                dets.append([[x1, y1, w, h], conf])
        
        # Update tracker
        tracks = self.tracker.update_tracks(dets, frame=frame)
        
        # Format output as [x1, y1, x2, y2, track_id, conf]
        results = []
        for track in tracks:
            if track.is_confirmed():
                ltrb = track.to_ltrb()
                track_id = track.track_id
                results.append([ltrb[0], ltrb[1], ltrb[2], ltrb[3], track_id, 1.0])
        
        return results