"""
AI Fireship Video Generator

A modern Python tool that converts markdown scripts into engaging Fireship-style videos
using the latest AI models including gpt-5, ElevenLabs TTS, and DALL-E 3.
"""

__version__ = "0.1.0"
__author__ = "AI Fireship Generator"
__email__ = "info@example.com"

from .core.generator import VideoGenerator
from .core.ai_analyzer import ContentAnalyzer
from .core.voice_engine import VoiceEngine
from .core.visual_engine import VisualEngine

__all__ = [
    "VideoGenerator",
    "ContentAnalyzer",
    "VoiceEngine",
    "VisualEngine",
]
