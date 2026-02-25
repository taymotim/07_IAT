"""
OpenGL Frame Recorder Module

A simple module to record OpenGL frames and convert them to video.

Usage:
    from opengl_recorder import FrameRecorder

    # Initialize
    recorder = FrameRecorder(output_dir='frames', fps=60, max_frames=600)

    # In your render loop:
    recorder.capture_frame(width, height)

    # When done:
    recorder.finalize()
"""

import os
import numpy as np
from PIL import Image
from OpenGL.GL import *
import subprocess


import numpy as np
from OpenGL.GL import *


class GLFrameRecorder:
    """
    Records OpenGL frames directly into RAM (no files, no ffmpeg).
    """

    def __init__(self, max_frames=None):
        self.max_frames = max_frames
        self.frames = []
        self.recording = False
        self.frame_count = 0

    def start(self):
        self.frames.clear()
        self.frame_count = 0
        self.recording = True

    def stop(self):
        self.recording = False

    def toggle(self):
        self.recording = not self.recording

    def capture(self, width, height):
        if not self.recording:
            return False

        if self.max_frames and self.frame_count >= self.max_frames:
            self.recording = False
            return False

        glReadBuffer(GL_FRONT)

        pixels = glReadPixels(
            0, 0,
            width, height,
            GL_RGB,
            GL_UNSIGNED_BYTE
        )

        frame = np.frombuffer(pixels, dtype=np.uint8)
        frame = frame.reshape((height, width, 3))
        frame = np.flipud(frame)  # OpenGL origin fix

        self.frames.append(frame)
        self.frame_count += 1

        return True

    def get_frames(self):
        """
        Returns list of numpy arrays: (H, W, 3), uint8
        """
        return self.frames

    def clear(self):
        self.frames.clear()
        self.frame_count = 0
