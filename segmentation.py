import cv2
import numpy as np

class VideoSegmenter:
    def __init__(self, motion_threshold=15.0, min_active_frames=5, min_idle_frames=10):
        """
        motion_threshold: Pixel difference threshold to consider a frame "moving".
        min_active_frames: Minimum frames of motion to trigger "RECORDING".
        min_idle_frames: Consecutive idle frames to trigger "FINISHED" (end of sign).
        """
        self.motion_threshold = motion_threshold
        self.min_active_frames = min_active_frames
        self.min_idle_frames = min_idle_frames
        
        self.prev_frame = None
        self.state = "IDLE" # IDLE, RECORDING
        self.frames_buffer = []
        
        self.active_counter = 0
        self.idle_counter = 0

    def process(self, frame):
        """
        Process a frame and return (state, segment).
        state: "IDLE", "RECORDING", "FINISHED"
        segment: List of frames if FINISHED, else None.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if self.prev_frame is None:
            self.prev_frame = gray
            return "IDLE", None

        # Compute frame difference
        frame_delta = cv2.absdiff(self.prev_frame, gray)
        thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
        
        # Dilate to fill in holes
        thresh = cv2.dilate(thresh, None, iterations=2)
        
        # Calculate motion score (percentage of changed pixels could be better, but contours work)
        # Simple metric: non-zero area
        motion_score = np.sum(thresh) / 255.0
        
        # Update previous frame
        self.prev_frame = gray

        # Heuristic: Normalize motion score roughly
        # 1000 pixels changing is a small movement
        is_moving = motion_score > self.motion_threshold * 100 # Scaling factor

        if is_moving:
            self.idle_counter = 0
            self.active_counter += 1
        else:
            self.idle_counter += 1
            # Don't reset active counter immediately to allow for brief pauses? 
            # No, we want strict active/idle for now.
            # actually, if we are recording, we tolerate some idle frames.

        # State Machine
        if self.state == "IDLE":
            if self.active_counter >= self.min_active_frames:
                self.state = "RECORDING"
                self.frames_buffer = [] # Start fresh or include the buffer leading up?
                # Ideally include the active frames that triggered it
                # For simplicity, we just start collecting now. 
                # Better: we could keep a small ring buffer of "pre-record" frames.
                print("Motion detected! Started recording.")
        
        elif self.state == "RECORDING":
            self.frames_buffer.append(frame)
            
            if self.idle_counter >= self.min_idle_frames:
                self.state = "IDLE"
                self.active_counter = 0
                print(f"Motion stopped. Segment finished with {len(self.frames_buffer)} frames.")
                
                # Return the captured segment
                segment = list(self.frames_buffer)
                self.frames_buffer = []
                return "FINISHED", segment

        return self.state, None
