# 🚀 AI Fireship Video Generator

Convert markdown scripts into viral Fireship-style videos using the **latest AI technology**:

- **gpt-5** for intelligent content analysis
- **ElevenLabs TTS** for high-quality voiceover
- **DALL-E 3** for dynamic meme/image generation
- **Advanced video composition** with modern effects

## ✨ Features

- 🧠 **AI-Powered Analysis**: gpt-5 analyzes your content for optimal pacing and meme opportunities
- 🎙️ **Premium Voiceover**: ElevenLabs TTS with voice selection based on content tone
- 🎨 **Dynamic Visuals**: DALL-E 3 generates relevant memes and illustrations automatically
- 🎬 **Professional Video**: 4K support, 60+ FPS, advanced transitions and effects
- ⚡ **Intelligent Timing**: AI determines optimal scene duration and meme placement
- 🎯 **Tech-Optimized**: Built specifically for programming and tech content

## 🔧 Prerequisites

- **Python 3.12+** - [Download here](https://www.python.org/downloads/)
- **FFmpeg** - For video processing
- **API Keys** - OpenAI (required), ElevenLabs (recommended)

### Installing FFmpeg

**macOS:**

```bash
brew install ffmpeg
```

**Ubuntu/Debian:**

```bash
sudo apt update && sudo apt install ffmpeg
```

**Windows:**
Download from [ffmpeg.org](https://ffmpeg.org/download.html)

## ⚡ Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd ai_fireship

# Install with pip (or use uv for faster installs)
pip install -e .

# Or install dependencies directly
pip install -r requirements.txt
```

### 2. Setup API Keys

Create a `.env` file:

```bash
# Required
OPENAI_API_KEY=your_openai_key_here

# Recommended (for better voice quality)
ELEVENLABS_API_KEY=your_elevenlabs_key_here

# Optional customization
VIDEO_RESOLUTION=1080p
VIDEO_FPS=60
ENABLE_MEME_GENERATION=true
```

### 3. Generate Your First Video

```bash
# Basic generation
fireship-gen generate sample_content.md

# With custom settings
fireship-gen generate sample_content.md -o my_video.mp4 -r 4k --fps 120

# Preview analysis first
fireship-gen generate sample_content.md --preview
```

## 🎬 Usage Examples

### Basic Commands

```bash
# Generate video with auto settings
fireship-gen generate tutorial.md

# Custom output and resolution
fireship-gen generate tutorial.md -o awesome.mp4 -r 1440p

# Add background music
fireship-gen generate tutorial.md -m background_music.mp3

# High-end production
fireship-gen generate tutorial.md -r 4k --fps 120 --quality ultra
```

### Advanced Options

| Option         | Description                        | Example             |
| -------------- | ---------------------------------- | ------------------- |
| `--preview`    | Analyze content without generating | `--preview`         |
| `--resolution` | Video resolution                   | `-r 4k`             |
| `--fps`        | Frame rate (24-120)                | `--fps 60`          |
| `--voice`      | Voice style                        | `--voice energetic` |
| `--no-memes`   | Disable meme generation            | `--no-memes`        |
| `--music`      | Add background music               | `-m song.mp3`       |
| `--quality`    | Video quality preset               | `--quality ultra`   |

### Voice Styles

- `energetic` - High-energy Fireship style (default)
- `professional` - Clear, professional tone
- `casual` - Conversational and relaxed
- `tech_focused` - Optimized for technical content
- `narrative` - Storytelling style

## 📝 Markdown Best Practices

Structure your content for optimal AI analysis:

````markdown
# Engaging Title (becomes intro scene)

## Problem Statement (sets up context)

Explain the issue or topic you're addressing.

## The Technical Details

```python
# Code blocks get special treatment
def example_function():
    return "AI will analyze and visualize this"
```
````

## Key Benefits

- Bullet points become enumerated sections
- AI determines pacing automatically
- Memes inserted based on content analysis

## Conclusion (gets special outro treatment)

Wrap up with impact and call-to-action.

````

## 🤖 AI Features

### gpt-5 Content Analysis
- **Scene Classification**: Automatically categorizes content (intro, explanation, code demo, etc.)
- **Emotional Tone Detection**: Adjusts voice and visuals based on content mood
- **Keyword Extraction**: Identifies tech terms for relevant meme generation
- **Optimal Timing**: AI determines ideal duration for each scene

### DALL-E 3 Visual Generation
- **Contextual Memes**: Generates memes relevant to your specific content
- **Technical Illustrations**: Creates diagrams and visual explanations
- **Brand Consistency**: Applies Fireship-style color schemes and effects

### ElevenLabs Voice Synthesis
- **Adaptive Voice Selection**: Chooses voice based on content analysis
- **Emphasis Detection**: Automatically emphasizes key technical terms
- **Emotional Modulation**: Adjusts tone for humor, excitement, or seriousness

## ⚙️ Configuration

### Environment Variables

```bash
# API Configuration
OPENAI_API_KEY=sk-...                    # Required
ELEVENLABS_API_KEY=your_key              # Optional but recommended
OPENAI_MODEL=gpt-5-2024-08-06          # Latest gpt-5 model

# Video Settings
VIDEO_WIDTH=1920                         # Or 3840 for 4K
VIDEO_HEIGHT=1080                        # Or 2160 for 4K
VIDEO_FPS=60                            # 24-120 supported
VIDEO_QUALITY=high                       # low/medium/high/ultra

# AI Behavior
ENABLE_MEME_GENERATION=true             # AI meme generation
MEME_FREQUENCY=0.3                      # 30% of scenes get memes
USE_AI_SCENE_ANALYSIS=true              # Advanced scene analysis
ENABLE_BACKGROUND_MUSIC=true            # Auto background music
````

### Check Configuration

```bash
fireship-gen config
```

## 🎯 Examples Gallery

### Tech Tutorial Example

```bash
fireship-gen examples  # View built-in examples
```

Sample content types that work great:

- **Framework Comparisons** (React vs Vue vs Angular)
- **Programming Concepts** (Async/Await, Type Systems)
- **Tech News** (New language features, tool releases)
- **Code Reviews** (Best practices, common mistakes)
- **Tutorial Walkthroughs** (Step-by-step guides)

## 🔧 Troubleshooting

### Common Issues

**API Key Errors:**

```bash
# Check your API keys
fireship-gen config

# Test OpenAI connection
python -c "from openai import OpenAI; print(OpenAI().models.list())"
```

**Video Quality Issues:**

```bash
# Increase quality settings
fireship-gen generate input.md --quality ultra -r 4k --fps 60
```

**Memory Issues:**

```bash
# For long videos, reduce resolution temporarily
fireship-gen generate large_file.md -r 720p --fps 30
```

**FFmpeg Not Found:**

```bash
# Verify FFmpeg installation
ffmpeg -version

# Add to PATH if needed (Windows)
set PATH=%PATH%;C:\path\to\ffmpeg\bin
```

## 🏗️ Architecture

### Core Components

- **`ContentAnalyzer`** - gpt-5 powered markdown analysis
- **`VoiceEngine`** - ElevenLabs TTS with intelligent voice selection
- **`VisualEngine`** - DALL-E 3 image generation and processing
- **`VideoComposer`** - Advanced video composition with effects
- **`CLI`** - Beautiful Typer/Rich command interface

### Processing Pipeline

1. **AI Analysis** - gpt-5 analyzes content structure and tone
2. **Voice Generation** - ElevenLabs creates high-quality narration
3. **Visual Creation** - DALL-E 3 generates relevant images/memes
4. **Video Composition** - Advanced effects, transitions, and timing
5. **Final Render** - Optimized MP4 output ready for upload

## 📊 Performance

- **4K Video**: ~2-3 minutes processing per minute of content
- **1080p Video**: ~1-2 minutes processing per minute of content
- **Memory Usage**: 2-4GB RAM for typical 5-minute videos
- **Storage**: ~100MB temp files per minute of video

## 🤝 Contributing

We welcome contributions! Areas for improvement:

- **New Voice Styles** - Add character voices or language support
- **Visual Effects** - Create new transition and animation styles
- **Content Types** - Optimize for different content categories
- **Performance** - Speed optimizations and parallel processing

## 📄 License

MIT License - see LICENSE file for details.

---

**Made with ❤️ and cutting-edge AI**

_Transform your markdown into viral videos with the power of gpt-5, ElevenLabs, and DALL-E 3!_
