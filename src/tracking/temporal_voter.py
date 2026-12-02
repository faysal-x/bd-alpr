"""
IoU-based box tracking with rolling majority voting.

Each track accumulates (text, score) observations over the last N frames and
reports the most common reading together with its mean confidence and the
number of frames that agreed. ``votes`` is what lets the CSV logger suppress
one-frame misreads before they are written.
"""
from collections import Counter, deque
from typing import List, NamedTuple, Sequence, Tuple

# Type alias
Box = Tuple[int, int, int, int]  # (x1, y1, x2, y2)


def compute_iou(box1: Box, box2: Box) -> float:
    """Intersection over Union of two boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - inter_area

    if union_area == 0:
        return 0.0
    return inter_area / union_area


class TrackResult(NamedTuple):
    """One stabilized reading for the current frame."""

    box: Box
    text: str
    score: float
    votes: int
    track_id: int


class Track:
    """One tracked text box with a rolling (text, score) history."""

    def __init__(
        self, box: Box, vote_buffer_size: int = 10, track_id: int = 0
    ) -> None:
        self.id = track_id
        self.box: Box = box
        self.texts: deque = deque(maxlen=vote_buffer_size)
        self.last_seen_frame: int = 0

    def add_text(self, text: str, score: float = 1.0) -> None:
        self.texts.append((text, float(score)))

    def majority_vote(self) -> Tuple[str, float, int]:
        """Return (winning_text, mean_score_of_winners, frames_agreed)."""
        if not self.texts:
            return "", 0.0, 0
        counter = Counter(text for text, _ in self.texts)
        text, votes = counter.most_common(1)[0]
        scores = [score for candidate, score in self.texts if candidate == text]
        return text, sum(scores) / len(scores), int(votes)


class TemporalVoter:
    def __init__(
        self,
        iou_threshold: float = 0.5,
        vote_buffer_size: int = 10,
        max_age: int = 5,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.vote_buffer_size = vote_buffer_size
        self.max_age = max_age
        self.tracks: List[Track] = []
        self.frame_count: int = 0
        self._next_track_id: int = 1

    def update(self, detections: Sequence) -> List[TrackResult]:
        """
        Update tracks with new detections.

        Parameters
        ----------
        detections : sequence of (box, text) or (box, text, score)

        Returns
        -------
        list of TrackResult for the current frame.
        """
        self.frame_count += 1

        # Mark all tracks as unseen for this frame
        for track in self.tracks:
            track.last_seen_frame = self.frame_count - 1

        used_tracks: set = set()
        results: List[TrackResult] = []

        for detection in detections:
            box, text = detection[0], detection[1]
            score = float(detection[2]) if len(detection) > 2 else 1.0

            best_iou = 0.0
            best_track_idx = None

            for idx, track in enumerate(self.tracks):
                if idx in used_tracks:
                    continue
                iou = compute_iou(box, track.box)
                if iou > best_iou:
                    best_iou = iou
                    best_track_idx = idx

            if best_iou >= self.iou_threshold and best_track_idx is not None:
                track = self.tracks[best_track_idx]
                track.box = box
                track.add_text(text, score)
                track.last_seen_frame = self.frame_count
                used_tracks.add(best_track_idx)
            else:
                track = Track(box, self.vote_buffer_size, self._next_track_id)
                self._next_track_id += 1
                track.add_text(text, score)
                track.last_seen_frame = self.frame_count
                self.tracks.append(track)
                used_tracks.add(len(self.tracks) - 1)

            voted_text, voted_score, votes = track.majority_vote()
            results.append(
                TrackResult(box, voted_text, voted_score, votes, track.id)
            )

        # Expire tracks unseen for more than max_age frames
        self.tracks = [
            t for t in self.tracks
            if self.frame_count - t.last_seen_frame <= self.max_age
        ]

        return results
