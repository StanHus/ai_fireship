# 🚀 AI Fireship Video Generator

Transform markdown scripts into **viral Fireship-style videos** using cutting-edge AI technology:

- **gpt-5** for intelligent content analysis and custom meme generation
- **ElevenLabs TTS** with turbo models for lightning-fast, high-quality voiceover
- **memegen.link API** for contextual programming memes
- **Advanced caching system** for reliable, efficient generation
- **Professional video composition** with modern effects and transitions

## ✨ Key Features

### 🧠 **AI-Powered Content Analysis**

- **Smart Scene Detection**: Automatically categorizes content (intro, explanation, code demo, conclusion)
- **Emotional Tone Analysis**: Adjusts voice delivery and meme selection based on content mood
- **Keyword Extraction**: Identifies programming terms for targeted meme generation
- **Dynamic Timing**: AI determines optimal duration and pacing for each scene

### 🎙️ **Premium Voice Generation**

- **ElevenLabs Turbo**: Ultra-fast voice synthesis with Fireship-style energy
- **Adaptive Voice Selection**: Chooses voice profile based on content analysis
- **Optimized Settings**: Configured for fast, expressive tech content delivery
- **Smart Caching**: Voice assets cached to prevent regeneration

### 🎨 **Custom Meme Generation**

- **40 Memes per Video**: High-frequency meme insertion (3.5s duration each)
- **30+ Templates**: drake, gru, fry, success, buzz, galaxy_brain, and many more
- **AI-Generated Text**: gpt-5 creates witty, relevant programming humor
- **memegen.link Integration**: Professional meme generation with perfect quality
- **Contextual Relevance**: Memes tailored to specific script content

### ⚡ **Enterprise Caching System**

- **Voice Asset Caching**: Reuse generated audio across sessions
- **Meme Asset Caching**: Store custom memes with metadata
- **Session Recovery**: Resume generation from cached assets if final render fails
- **Automatic Cleanup**: Intelligent cache management (7-day retention)
- **Performance Stats**: Monitor cache efficiency and storage usage

### 🎬 **Professional Video Production**

- **4K Support**: Up to 3840x2160 resolution
- **High Frame Rates**: 24-120 FPS support
- **Aspect Ratio Preservation**: Memes maintain original proportions on black backgrounds
- **Dynamic Duration**: Video length matches exact audio duration
- **Modern Effects**: Transitions, color grading, and Fireship-style branding

## 🔧 Prerequisites

- **Python 3.12+** - [Download here](https://www.python.org/downloads/)
- **FFmpeg** - For video processing ([Installation guide](https://ffmpeg.org/download.html))
- **API Keys**:
  - **OpenAI API Key** (required) - For gpt-5 content analysis and meme generation
  - **ElevenLabs API Key** (required) - For high-quality voice synthesis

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
Download from [ffmpeg.org](https://ffmpeg.org/download.html) and add to PATH

## ⚡ Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd ai_fireship

# Install with pip
pip install -e .
```

### 2. Setup API Keys

Create a `.env` file in the project root:

```bash
# Required API Keys
OPENAI_API_KEY=sk-proj-your_openai_key_here
ELEVENLABS_API_KEY=sk_your_elevenlabs_key_here

# Model Configuration
OPENAI_MODEL=gpt-5                    # Use gpt-5 for meme generation
ELEVENLABS_VOICE_ID=UgBBYS2sOqTuMpoF3BR0  # Adam voice (energetic)

# Video Settings (optimized for speed and quality)
VIDEO_WIDTH=1920
VIDEO_HEIGHT=1080
VIDEO_FPS=60
VIDEO_QUALITY=high

# AI Behavior (optimized settings)
ENABLE_MEME_GENERATION=true
MEMES_COUNT=40                        # More memes for engagement
MEME_DURATION_SECONDS=3.5            # Faster pacing
MEME_FREQUENCY=0.4                   # 40% chance per section

# Advanced Features
USE_AI_SCENE_ANALYSIS=true
ENABLE_BACKGROUND_MUSIC=true
USE_ADVANCED_TRANSITIONS=true
```

### 3. Generate Your First Video

```bash
# Basic generation
python -m ai_fireship.cli generate your_script.md

# With custom settings
python -m ai_fireship.cli generate your_script.md -o awesome_video.mp4 -r 4k --fps 60

# Preview content analysis first
python -m ai_fireship.cli generate your_script.md --preview
```

## 🎬 Usage Examples

### Basic Commands

```bash
# Generate with optimized settings
python -m ai_fireship.cli generate tutorial.md

# High-quality 4K production
python -m ai_fireship.cli generate tutorial.md -o viral_video.mp4 -r 4k --quality ultra

# Add background music
python -m ai_fireship.cli generate tutorial.md -m background_music.mp3

# Different voice styles
python -m ai_fireship.cli generate tutorial.md --voice professional
```

### Advanced Options

| Option         | Description                        | Example               |
| -------------- | ---------------------------------- | --------------------- |
| `--preview`    | Analyze content without generating | `--preview`           |
| `--resolution` | Video resolution                   | `-r 4k` or `-r 1080p` |
| `--fps`        | Frame rate (24-120)                | `--fps 60`            |
| `--voice`      | Voice style                        | `--voice energetic`   |
| `--no-memes`   | Disable meme generation            | `--no-memes`          |
| `--music`      | Add background music               | `-m song.mp3`         |
| `--quality`    | Video quality preset               | `--quality ultra`     |
| `--output`     | Custom output filename             | `-o my_video.mp4`     |
| `--force`      | Overwrite existing files           | `--force`             |

## 📝 Writing Great Scripts

Structure your markdown for optimal AI analysis:

````markdown
# Engaging Title That Hooks Viewers

## The Problem (AI creates suspenseful intro memes)

Start with the pain point or challenge that developers face.

## The Solution Explained

```python
# Code blocks get special treatment with syntax highlighting
def revolutionary_approach():
    return "AI analyzes and creates relevant memes for this"
```

### Key Benefits

- Bullet points become enumerated sections
- AI generates memes based on each benefit
- Perfect for comparison content

## Advanced Implementation

```javascript
// Multiple code languages supported
const result = await advancedFeature({
  performance: "lightning fast",
  reliability: "enterprise grade",
});
```

## Conclusion (Gets special outro treatment)

Wrap up with impact, results, and call-to-action.
````

### Content Types That Work Great

- **Framework Comparisons** (React vs Vue vs Angular)
- **Programming Tutorials** (Step-by-step walkthroughs)
- **Tech News & Analysis** (New features, tool reviews)
- **Best Practices** (Code quality, architecture patterns)
- **Problem Solving** (Debugging, optimization techniques)

## 🤖 AI-Powered Features

### gpt-5 Content Analysis

- **Scene Classification**: Automatically categorizes content for optimal pacing
- **Emotional Tone Detection**: Adjusts voice settings and meme selection
- **Keyword Extraction**: Identifies tech terms for contextual meme generation
- **Timing Optimization**: Determines ideal duration for each scene

### Custom Meme Generation

- **Template Selection**: Chooses from 30+ popular meme formats
- **Text Generation**: Creates witty, programming-relevant captions
- **Context Awareness**: Tailors humor to specific script content
- **Quality Assurance**: Professional meme generation via memegen.link API

### Voice Synthesis Optimization

- **Turbo Models**: ElevenLabs eleven_turbo_v2 for fastest generation
- **Dynamic Settings**: Adjusts stability, similarity, and style per scene
- **Emotional Delivery**: Matches voice energy to content mood
- **Technical Clarity**: Optimized for programming terminology

## 🎯 Performance & Caching

### Caching System Benefits

- **⚡ Speed**: Cached assets enable instant regeneration
- **💰 Cost Savings**: Reduces API calls for repeated content
- **🛡️ Reliability**: No asset loss if final video generation fails
- **📊 Intelligence**: Smart cache management with automatic cleanup

### Cache Statistics

```bash
# View current cache status
python -c "
from ai_fireship.core.cache_manager import AssetCacheManager
cache = AssetCacheManager()
print('Cache Stats:', cache.get_cache_stats())
"
```

### Performance Metrics

- **Voice Generation**: ~15-30 seconds (with caching: instant)
- **Meme Generation**: ~2-3 seconds per meme (with caching: instant)
- **4K Video Rendering**: ~2-3 minutes for 1-minute content
- **1080p Video Rendering**: ~1-2 minutes for 1-minute content
- **Cache Efficiency**: 70-90% hit rate for repeated content

## 🎨 Available Meme Templates

The system includes 30+ professional meme templates:

### Popular Programming Memes

- **`drake`** - Two-panel approval/disapproval
- **`gru`** - Four-panel plan gone wrong
- **`success`** - Success Kid fist pump
- **`fry`** - Futurama Fry suspicious look
- **`buzz`** - "X everywhere" Buzz Lightyear
- **`gb`** (galaxy_brain) - Four-panel expanding brain
- **`blb`** (bad_luck_brian) - Unfortunate situations
- **`dwight`** - Schrute Facts explanations
- **`astronaut`** - "Always has been" revelation
- **`both`** - "Why not both?" girl

### Tech-Specific Templates

- **`philosoraptor`** - Deep technical questions
- **`clever`** - "Clever girl" Jurassic Park
- **`roll_safe`** - Guy tapping temple wisdom
- **`older`** - "It's an older code, but it checks out"
- **`cbg`** (comic_book_guy) - "Worst [X] ever"
- **`chair`** - American Chopper argument
- **`insanity`** - Insanity Wolf extreme actions

## 🎛️ Speed Configuration

Want to adjust voice speed or meme timing? Here's exactly where to make changes:

### Voice Speed Settings

**Location:** `ai_fireship/core/voice_engine.py` (lines 194-196)

```python
# Base settings optimized for clear, engaging delivery
stability = 0.70  # Lower = faster speech (0.5-0.8 range)
similarity_boost = 0.85  # Keep high for quality
style = 0.35  # Higher = more expressive (0.2-0.5 range)
```

**Speed Control:**

- **Faster speech**: Reduce `stability` to 0.60-0.65
- **Slower speech**: Increase `stability` to 0.75-0.80
- **More energetic**: Increase `style` to 0.40-0.45
- **More controlled**: Decrease `style` to 0.25-0.30

### Voice Model Selection

**Location:** `ai_fireship/core/voice_engine.py` (line 255)

```python
"model_id": "eleven_multilingual_v2",  # Current model
```

**Available Models:**

- `eleven_turbo_v2` - Fastest generation, good quality
- `eleven_multilingual_v2` - Higher quality, slower generation
- `eleven_monolingual_v1` - Highest quality, slowest

### Meme Timing Settings

**Location:** `.env` file

```bash
MEME_DURATION_SECONDS=7.0  # Seconds each meme displays
MEMES_COUNT=30             # Total memes per video
MEME_FREQUENCY=0.4         # 40% of content gets memes
```

**Timing Control:**

- **Faster pacing**: Reduce to `5.0` or `6.0` seconds
- **Slower pacing**: Increase to `8.0` or `9.0` seconds
- **More memes**: Increase `MEMES_COUNT` to 40-50
- **Fewer memes**: Decrease `MEMES_COUNT` to 20-25

## ⚙️ Configuration

### Environment Variables

```bash
# Core API Configuration
OPENAI_API_KEY=sk-proj-...              # Required for gpt-5
ELEVENLABS_API_KEY=sk_...               # Required for voice
OPENAI_MODEL=gpt-5                      # Model for meme generation

# Voice Settings
ELEVENLABS_VOICE_ID=UgBBYS2sOqTuMpoF3BR0  # Adam voice (energetic)

# Video Production
VIDEO_WIDTH=1920                        # 1920 or 3840 (4K)
VIDEO_HEIGHT=1080                       # 1080 or 2160 (4K)
VIDEO_FPS=60                           # 24-120 FPS
VIDEO_QUALITY=high                      # low/medium/high/ultra

# Meme Generation (Optimized Settings)
MEMES_COUNT=40                         # Number of memes per video
MEME_DURATION_SECONDS=3.5             # Duration per meme
MEME_FREQUENCY=0.4                    # 40% of content gets memes

# AI Features
ENABLE_MEME_GENERATION=true           # Custom meme generation
ENABLE_DYNAMIC_PACING=true           # AI-driven timing
USE_AI_SCENE_ANALYSIS=true           # Advanced content analysis
ENABLE_BACKGROUND_MUSIC=true         # Auto background audio
```

### Voice Styles Available

| Style          | Description                   | Use Case               |
| -------------- | ----------------------------- | ---------------------- |
| `energetic`    | High-energy Fireship style    | Tech news, tutorials   |
| `professional` | Clear, authoritative          | Technical explanations |
| `casual`       | Conversational, relaxed       | Code reviews           |
| `tech_focused` | Optimized for technical terms | Deep-dive content      |
| `narrative`    | Storytelling style            | Case studies           |

## 🔧 Troubleshooting

### Common Issues

**Cache Management:**

```bash
# Clear cache if needed
python -c "
from ai_fireship.core.cache_manager import AssetCacheManager
cache = AssetCacheManager()
cache.clear_cache()
"

# View cache statistics
python -c "
from ai_fireship.core.cache_manager import AssetCacheManager
cache = AssetCacheManager()
print(cache.get_cache_stats())
"
```

**API Key Issues:**

```bash
# Test OpenAI connection
python -c "from openai import OpenAI; client = OpenAI(); print('OpenAI connected!')"

# Test ElevenLabs connection
curl -X GET "https://api.elevenlabs.io/v1/voices" -H "xi-api-key: YOUR_API_KEY"
```

**Video Quality Issues:**

```bash
# Force high quality
python -m ai_fireship.cli generate script.md --quality ultra -r 4k --fps 60

# Memory-friendly settings
python -m ai_fireship.cli generate script.md -r 1080p --fps 30
```

**FFmpeg Issues:**

```bash
# Verify FFmpeg installation
ffmpeg -version

# Check codecs
ffmpeg -codecs | grep h264
```

## 🏗️ Architecture

### Core Components

- **`AssetCacheManager`** - Enterprise-grade caching system
- **`ContentAnalyzer`** - gpt-5 powered content analysis
- **`VoiceEngine`** - ElevenLabs integration with caching
- **`VisualEngine`** - Custom meme generation with memegen.link
- **`VideoComposer`** - Advanced video effects and composition

### Processing Pipeline

1. **Session Setup** - Create cache session and cleanup old assets
2. **Content Analysis** - gpt-5 analyzes markdown structure and tone
3. **Voice Generation** - ElevenLabs creates narration (cached for reuse)
4. **Meme Creation** - AI generates contextual memes (cached with metadata)
5. **Video Composition** - Professional effects, transitions, and timing
6. **Final Render** - Optimized MP4 output with aspect ratio preservation
7. **Cache Update** - Store assets for future sessions

## 📊 Example Output

A typical 1-minute script generates:

- **1 high-quality voiceover** (cached for reuse)
- **40 custom memes** (3.5s each, professionally generated)
- **1 final video** (synced to exact audio duration)
- **Cache entries** (voice + memes + session metadata)

**File Sizes:**

- Voice cache: ~500KB - 2MB per minute
- Meme cache: ~50-200KB per meme
- Final 1080p video: ~3-8MB per minute
- Final 4K video: ~15-30MB per minute

## 🚀 Getting Started Checklist

- [ ] Install Python 3.12+ and FFmpeg
- [ ] Get OpenAI API key (gpt-5 access required)
- [ ] Get ElevenLabs API key (for voice generation)
- [ ] Clone repository and install dependencies
- [ ] Create `.env` file with API keys
- [ ] Write your first markdown script
- [ ] Run: `python -m ai_fireship.cli generate your_script.md`
- [ ] Enjoy your viral-ready video! 🎉

## 🤝 Contributing

We welcome contributions! Priority areas:

- **New Meme Templates** - Add popular formats to the template library
- **Voice Optimization** - Improve speed and quality settings
- **Cache Efficiency** - Optimize storage and retrieval algorithms
- **Video Effects** - Create new transitions and animations
- **Performance** - Speed improvements and parallel processing

## 📄 License

MIT License - see LICENSE file for details.

---

**🔥 Made with cutting-edge AI technology**

_Transform your markdown into viral programming content with gpt-5, ElevenLabs, and professional video production!_

**Ready to go viral?** ⚡ Generate your first video in under 5 minutes! 🚀
