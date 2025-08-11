"""
Visual Engine with DALL-E 3 for dynamic image and meme generation
"""

import asyncio
import os
import random
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path
import tempfile
import json
from dataclasses import dataclass
from enum import Enum

import httpx
from openai import AsyncOpenAI
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
import cv2
import numpy as np
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
import urllib.parse
import base64

from .ai_analyzer import Scene, SceneType
from .cache_manager import AssetCacheManager
from .meme_strategy_engine import MemeStrategyEngine

console = Console()


class VisualStyle(Enum):
    MEME = "meme"
    DIAGRAM = "diagram"
    CODE_VISUALIZATION = "code_viz"
    ABSTRACT_CONCEPT = "abstract"
    TECH_ILLUSTRATION = "tech_illus"


@dataclass
class GeneratedVisual:
    """Represents a generated visual asset"""
    path: str
    style: VisualStyle
    relevance_score: float
    description: str
    duration_hint: float


class WebSearchEngine:
    """Web search integration for finding memes and images"""

    def __init__(self, openai_api_key: str):
        self.openai_client = AsyncOpenAI(api_key=openai_api_key)

        # Popular meme/image sources
        self.meme_sources = [
            "imgflip.com",
            "knowyourmeme.com",
            "reddit.com/r/ProgrammerHumor",
            "reddit.com/r/memes",
            "9gag.com"
        ]

        # Unsplash API for high-quality images (free tier)
        self.unsplash_access_key = "your_unsplash_key"  # Can be added to env

    async def search_relevant_memes(self, keywords: List[str], content_context: str) -> List[str]:
        """Use web search to find relevant memes"""

        # Use WebSearch to find meme URLs
        search_queries = self._generate_meme_search_queries(
            keywords, content_context)

        found_urls = []
        # Limit to 3 searches to avoid rate limits
        for query in search_queries[:3]:
            try:
                # Use WebSearch tool to find meme images
                urls = await self._web_search_images(query)
                found_urls.extend(urls[:2])  # Take top 2 from each search
            except Exception as e:
                console.print(
                    f"[yellow]Web search failed for '{query}': {e}[/yellow]")

        return found_urls[:5]  # Return max 5 URLs

    def _generate_meme_search_queries(self, keywords: List[str], context: str) -> List[str]:
        """Generate targeted search queries for memes"""

        queries = []

        # Tech-specific meme searches
        for keyword in keywords[:3]:
            queries.extend([
                f"{keyword} meme programming",
                f"{keyword} developer meme",
                f"{keyword} coding humor",
            ])

        # Context-based searches
        if "javascript" in context.lower():
            queries.append("javascript weird behavior meme")
        if "python" in context.lower():
            queries.append("python programming meme")
        if "react" in context.lower():
            queries.append("react hooks meme")
        if "error" in context.lower():
            queries.append("coding error debugging meme")

        return list(set(queries))  # Remove duplicates

    async def _web_search_images(self, query: str) -> List[str]:
        """Search for images using multiple sources"""

        urls = []

        # Try Unsplash API first for high-quality images
        unsplash_urls = await self._search_unsplash(query)
        urls.extend(unsplash_urls)

        # Try Imgflip meme search
        imgflip_urls = await self._search_imgflip(query)
        urls.extend(imgflip_urls)

        # Use GPT as intelligent fallback
        if len(urls) < 3:
            gpt_urls = await self._gpt_suggest_images(query)
            urls.extend(gpt_urls)

        return urls[:5]

    async def _search_unsplash(self, query: str) -> List[str]:
        """Search Unsplash for high-quality images"""

        try:
            # Unsplash has a free tier - 50 requests/hour
            url = "https://api.unsplash.com/search/photos"
            headers = {
                "Authorization": f"Client-ID {self.unsplash_access_key}"
            } if self.unsplash_access_key != "your_unsplash_key" else {}

            params = {
                "query": query,
                "per_page": 3,
                "orientation": "landscape"
            }

            async with httpx.AsyncClient() as client:
                response = await client.get(url, headers=headers, params=params)

                if response.status_code == 200:
                    data = response.json()
                    return [photo["urls"]["regular"] for photo in data.get("results", [])]

        except Exception as e:
            console.print(f"[yellow]Unsplash search failed: {e}[/yellow]")

        return []

    async def _search_imgflip(self, query: str) -> List[str]:
        """Search for popular meme templates on Imgflip"""

        try:
            # Imgflip has a free API for meme templates
            url = "https://api.imgflip.com/get_memes"

            async with httpx.AsyncClient() as client:
                response = await client.get(url)

                if response.status_code == 200:
                    data = response.json()
                    memes = data.get("data", {}).get("memes", [])

                    # Filter memes by relevance to query
                    relevant_memes = []
                    query_words = query.lower().split()

                    for meme in memes[:20]:  # Check top 20 popular memes
                        meme_name = meme["name"].lower()
                        if any(word in meme_name for word in query_words):
                            relevant_memes.append(meme["url"])

                    return relevant_memes[:3]

        except Exception as e:
            console.print(f"[yellow]Imgflip search failed: {e}[/yellow]")

        return []

    async def _gpt_suggest_images(self, query: str) -> List[str]:
        """Use gpt-5 to suggest relevant image URLs"""

        try:
            response = await self.openai_client.chat.completions.create(
                model="gpt-5",
                messages=[
                    {
                        "role": "system",
                        "content": """You are a meme and image curator for tech content. Given a search query, suggest 3-5 REAL, working image URLs from popular meme sites.
                        
                        Focus on:
                        - imgflip.com direct image links
                        - knowyourmeme.com images  
                        - Popular tech/programming memes
                        - Well-known meme templates
                        
                        Return only valid HTTPS URLs, one per line. No explanations."""
                    },
                    {
                        "role": "user",
                        "content": f"Find meme/image URLs for: {query}"
                    }
                ],
                max_tokens=300
            )

            # Parse URLs from response
            content = response.choices[0].message.content
            urls = []

            for line in content.split('\n'):
                line = line.strip()
                if line.startswith('http') and ('.jpg' in line or '.png' in line or '.gif' in line):
                    urls.append(line)

            return urls[:3]

        except Exception:
            # Return curated fallback meme URLs that are likely to work
            fallback_memes = [
                "https://i.imgflip.com/6yvx0p.jpg",  # This is fine
                "https://i.imgflip.com/8h35ig.jpg",  # Programming meme
                "https://i.imgflip.com/7w8qwp.jpg",  # Generic dev meme
                "https://i.imgflip.com/7kqyen.jpg",  # JS weird behavior
                "https://i.imgflip.com/8h35zg.jpg",  # 404 error meme
            ]

            # Return 2-3 random fallbacks
            import random
            return random.sample(fallback_memes, min(3, len(fallback_memes)))


class VisualEngine:
    """Advanced visual generation using DALL-E 3, web search, and image processing"""

    def __init__(self, openai_api_key: str):
        self.openai_client = AsyncOpenAI(api_key=openai_api_key)
        self.web_search = WebSearchEngine(openai_api_key)
        self.temp_dir = Path(tempfile.mkdtemp(prefix="fireship_visuals_"))

        # Cache for downloaded images to avoid redownloads
        self.image_cache = {}
        self.cache_dir = self.temp_dir / "cache"
        self.cache_dir.mkdir(exist_ok=True)

        # Initialize asset cache manager
        self.cache_manager = AssetCacheManager()

        # Initialize strategic meme engine
        self.meme_strategy_engine = MemeStrategyEngine(openai_api_key)

        # Fireship-style color palette
        self.brand_colors = {
            "primary": "#FF6B6B",    # Coral red
            "secondary": "#4ECDC4",  # Teal
            "accent": "#45B7D1",     # Blue
            "dark": "#2C3E50",       # Dark blue
            "light": "#ECF0F1",      # Light gray
            "warning": "#F39C12",    # Orange
            "success": "#27AE60",    # Green
        }

        # Pre-made meme templates for fast generation
        self.meme_templates = [
            "distracted_boyfriend",
            "drake_pointing",
            "this_is_fine",
            "expanding_brain",
            "change_my_mind",
            "two_buttons",
            "surprised_pikachu"
        ]

    async def generate_scene_visuals(self, scenes: List[Scene]) -> List[List[GeneratedVisual]]:
        """Generate visual assets for all scenes"""

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console
        ) as progress:

            task = progress.add_task(
                "🎨 Generating visuals...", total=len(scenes))

            all_visuals = []
            for i, scene in enumerate(scenes):
                progress.update(
                    task, description=f"🎨 Creating visuals {i+1}/{len(scenes)}")

                scene_visuals = await self.generate_visuals_for_scene(scene, i)
                all_visuals.append(scene_visuals)

                progress.advance(task)

            progress.update(task, description="✅ All visuals generated")

        return all_visuals

    async def generate_visuals_for_scene(self, scene: Scene, scene_index: int) -> List[GeneratedVisual]:
        """Generate visuals for a single scene based on AI analysis"""
        visuals = []

        # Determine visual needs based on scene analysis
        if scene.meme_opportunity > 0.6 and scene.emotional_tone == "humorous":
            # High meme opportunity - generate meme
            meme = await self._generate_meme(scene, scene_index)
            if meme:
                visuals.append(meme)

        if scene.scene_type == SceneType.CODE_DEMO:
            # Generate code visualization
            code_viz = await self._generate_code_visualization(scene, scene_index)
            if code_viz:
                visuals.append(code_viz)

        # Always generate at least one background/concept image
        concept_image = await self._generate_concept_image(scene, scene_index)
        if concept_image:
            visuals.append(concept_image)

        # Generate additional visuals if scene is long
        if scene.duration_hint > 6.0:
            extra_visual = await self._generate_supplementary_visual(scene, scene_index)
            if extra_visual:
                visuals.append(extra_visual)

        return visuals

    async def _generate_meme(self, scene: Scene, scene_index: int) -> Optional[GeneratedVisual]:
        """Generate a relevant meme using web search + DALL-E 3 fallback"""

        # Try to fetch relevant web memes first
        web_meme = await self._fetch_web_meme(scene, scene_index)
        if web_meme:
            return web_meme

        # Fallback to DALL-E 3 generation if web memes fail
        try:
            meme_prompt = self._create_meme_prompt(scene)

            response = await self.openai_client.images.generate(
                model="dall-e-2",  # Faster than DALL-E 3
                prompt=meme_prompt,
                size="512x512",    # Smaller for speed
                n=1
            )

            image_url = response.data[0].url
            image_path = await self._download_and_save_image(
                image_url,
                f"meme_{scene_index}.png"
            )

            processed_path = await self._apply_meme_styling(image_path)

            return GeneratedVisual(
                path=processed_path,
                style=VisualStyle.MEME,
                relevance_score=scene.meme_opportunity,
                description=f"AI Generated Meme: {scene.content[:50]}...",
                duration_hint=min(3.0, scene.duration_hint * 0.4)
            )

        except Exception as e:
            console.print(
                f"[yellow]DALL-E meme generation failed: {e}[/yellow]")
            return await self._create_fallback_meme(scene, scene_index)

    async def _fetch_web_meme(self, scene: Scene, scene_index: int) -> Optional[GeneratedVisual]:
        """Generate a custom meme using memegen.link API based on scene content"""
        try:
            # Check cache first
            cached_meme = self.cache_manager.get_cached_meme(
                scene.content, scene_index)
            if cached_meme:
                return GeneratedVisual(
                    path=cached_meme,
                    style=VisualStyle.MEME,
                    relevance_score=scene.meme_opportunity * 1.5,
                    description="Cached custom meme",
                    duration_hint=min(3.0, scene.duration_hint * 0.4)
                )

            console.print(
                f"[cyan]🎨 Generating custom meme for scene content...[/cyan]")

            # Generate meme text based on scene content and keywords
            meme_data = await self._generate_meme_content(scene)
            if not meme_data:
                return None

            template, top_text, bottom_text = meme_data

            # Create meme URL using memegen.link API
            meme_url = self._create_memegen_url(
                template, top_text, bottom_text)

            console.print(
                f"[dim cyan]Generated: {template} - '{top_text}' / '{bottom_text}'[/dim cyan]")

            # Download the generated meme
            async with httpx.AsyncClient(timeout=15.0) as client:
                response = await client.get(meme_url)

                if response.status_code == 200:
                    try:
                        image_path = await self._download_and_save_image(
                            meme_url,
                            f"memegen_meme_{scene_index}.jpg"
                        )

                        # Verify image was downloaded successfully
                        if Path(image_path).exists() and Path(image_path).stat().st_size > 1000:
                            processed_path = await self._apply_meme_styling(image_path)

                            # Cache the generated meme
                            meme_metadata = {
                                "template": template,
                                "top_text": top_text,
                                "bottom_text": bottom_text,
                                "url": meme_url
                            }
                            self.cache_manager.cache_meme_asset(
                                scene.content, processed_path, scene_index, meme_metadata)

                            console.print(
                                f"[green]✅ Generated custom meme: {template}[/green]")

                            return GeneratedVisual(
                                path=processed_path,
                                style=VisualStyle.MEME,
                                relevance_score=scene.meme_opportunity * 1.5,  # High bonus for custom memes
                                description=f"Custom: {top_text[:20]}...",
                                duration_hint=min(
                                    3.0, scene.duration_hint * 0.4)
                            )

                    except Exception as e:
                        console.print(
                            f"[yellow]Failed to download generated meme: {e}[/yellow]")

        except Exception as e:
            console.print(
                f"[yellow]Custom meme generation failed: {e}[/yellow]")

        return None

    async def _generate_meme_content(self, scene: Scene) -> Optional[tuple]:
        """Generate meme template and text based on scene content using AI"""
        try:
            # Create a prompt for AI to generate relevant meme content
            content_summary = scene.content[:200] + \
                ("..." if len(scene.content) > 200 else "")
            keywords_str = ", ".join(scene.keywords[:5])

            system_prompt = f"""You are a meme generator for tech content. Based on the provided content and keywords, select an appropriate meme template and create witty, relatable text.

Popular meme templates available:
- drake: two-panel drake pointing (disapproval/approval)
- buzz: Buzz Lightyear "X everywhere" 
- fry: Futurama Fry suspicious/thinking
- doge: Doge "much wow" format
- db: Distracted Boyfriend (guy looking at another girl)
- cmm: Change My Mind (Steven Crowder table)
- gb: Galaxy Brain (4-panel expanding brain)
- both: "Why not both?" girl
- pigeon: "Is this a [X]?" butterfly meme
- woman_yelling_cat: woman pointing/cat at table
- gru: Gru's Plan (4-panel plan gone wrong)
- success: Success Kid (fist pump baby)
- blb: Bad Luck Brian (unfortunate situations)
- dwight: Schrute Facts (Dwight explaining)
- interesting: Most Interesting Man ("I don't always...")
- awesome: Socially Awesome Penguin (green background)
- awkward: Socially Awkward Penguin (blue background)
- afraid: Too Afraid to Ask Andy
- philosoraptor: Thinking Raptor (philosophical questions)
- clever: Clever Girl (Jurassic Park)
- insanity: Insanity Wolf (extreme actions)
- bihw: "It ain't much but it's honest work"
- fwp: First World Problems (suburban girl)
- cbg: Comic Book Guy ("worst [X] ever")
- roll_safe: Roll Safe (guy tapping temple)
- older: "It's an older code, but it checks out"
- chair: American Chopper argument
- cheems: Cheems (doge with speech impediment)
- disaster_girl: Disaster Girl (girl smiling at fire)
- bad: "Your X is bad and you should feel bad"
- astronaut: "Wait it's all X?" "Always has been"
- bender: "I'm gonna build my own X with blackjack"
- captain: "Look at me, I'm the captain now"
- ch: Captain Hindsight ("If you wanted X, you should have Y")
- cryingfloor: Crying on Floor
- crazypills: "I feel like I'm taking crazy pills"

Content: {content_summary}
Keywords: {keywords_str}

Return ONLY in this format:
TEMPLATE: template_name
TOP: top text (keep under 40 chars)
BOTTOM: bottom text (keep under 40 chars, can be empty for single-text memes)

Make it funny, relatable to developers/tech workers, and relevant to the content."""

            response = await self.openai_client.chat.completions.create(
                model="gpt-5",  # Use GPT-5 for better meme creativity
                messages=[
                    {"role": "system", "content": system_prompt}
                ],
                max_tokens=150,
                temperature=0.8  # Higher creativity
            )

            result = response.choices[0].message.content.strip()

            # Parse the response
            template = None
            top_text = ""
            bottom_text = ""

            for line in result.split('\n'):
                line = line.strip()
                if line.startswith('TEMPLATE:'):
                    template = line.replace('TEMPLATE:', '').strip()
                elif line.startswith('TOP:'):
                    top_text = line.replace('TOP:', '').strip()
                elif line.startswith('BOTTOM:'):
                    bottom_text = line.replace('BOTTOM:', '').strip()

            if template and top_text:
                return (template, top_text, bottom_text)

        except Exception as e:
            console.print(
                f"[yellow]AI meme content generation failed: {e}[/yellow]")

        # Fallback to simple template selection
        return self._get_fallback_meme_content(scene)

    def _get_fallback_meme_content(self, scene: Scene) -> tuple:
        """Fallback meme content generation without AI"""
        # Simple template selection based on keywords
        tech_keywords = ['javascript', 'python',
                         'code', 'bug', 'error', 'programming']
        work_keywords = ['deadline', 'meeting', 'boss', 'project', 'team']

        if any(kw in scene.keywords for kw in tech_keywords):
            return ("fry", "Not sure if bug", "Or feature")
        elif any(kw in scene.keywords for kw in work_keywords):
            return ("drake", "Working overtime", "Work-life balance")
        else:
            return ("both", "Good code", "Why not both?")

    def _create_memegen_url(self, template: str, top_text: str, bottom_text: str = "") -> str:
        """Create a memegen.link URL for the meme"""
        # Clean and encode text for URL
        def clean_text(text: str) -> str:
            if not text:
                return "_"
            # Replace spaces with underscores, handle special characters
            text = text.replace(" ", "_")
            text = text.replace("?", "~q")
            text = text.replace("%", "~p")
            text = text.replace("#", "~h")
            text = text.replace("/", "~s")
            text = text.replace("\\", "~b")
            text = text.replace('"', "''")
            return text

        top_clean = clean_text(top_text)
        bottom_clean = clean_text(bottom_text) if bottom_text else "_"

        # Create the URL
        if bottom_text:
            url = f"https://api.memegen.link/images/{template}/{top_clean}/{bottom_clean}.jpg"
        else:
            url = f"https://api.memegen.link/images/{template}/{top_clean}.jpg"

        return url

    def _select_most_relevant_meme(self, memes: List[dict], keywords: List[str]) -> dict:
        """Select the most relevant meme based on enhanced keyword matching and quality"""
        if not memes:
            return {}

        best_score = 0
        best_meme = memes[0]  # Default to first meme

        for meme in memes:
            title = meme.get('title', '').lower()
            score = 0

            # Score based on keyword matches in title
            for keyword in keywords:
                if keyword.lower() in title:
                    score += 3  # Exact keyword match (increased weight)

                # Partial matches for compound keywords
                if any(part in title for part in keyword.lower().split()):
                    score += 1.5

            # Enhanced programming-related bonus
            prog_terms = [
                'code', 'programming', 'dev', 'developer', 'bug', 'error',
                'javascript', 'python', 'react', 'api', 'database', 'server',
                'frontend', 'backend', 'framework', 'library', 'algorithm',
                'deployment', 'testing', 'debug', 'stackoverflow', 'github',
                'pull request', 'merge', 'commit', 'repo', 'docker', 'ci/cd'
            ]
            for term in prog_terms:
                if term in title:
                    score += 2.0  # Higher bonus for tech terms

            # Bonus for work/productivity related terms (relevant to AI coaching content)
            work_terms = [
                'work', 'job', 'boss', 'meeting', 'deadline', 'productivity',
                'efficiency', 'time', 'schedule', 'task', 'project', 'team',
                'management', 'stress', 'burnout', 'remote', 'office'
            ]
            for term in work_terms:
                if term in title:
                    score += 1.8

            # Quality indicators
            ups = meme.get('ups', 0)
            if ups > 1000:
                score += 1.0  # Popular memes are usually better
            elif ups > 500:
                score += 0.5

            # Prefer shorter, clearer titles
            if len(title) < 50:
                score += 0.5
            elif len(title) > 150:
                score -= 0.5

            if score > best_score:
                best_score = score
                best_meme = meme

        return best_meme

    def _is_meme_appropriate(self, meme: dict) -> bool:
        """Check if meme is appropriate based on title and other criteria"""
        title = meme.get('title', '').lower()

        # Filter out inappropriate content keywords
        inappropriate_keywords = [
            'nsfw', 'porn', 'sex', 'nude', 'naked', 'explicit', 'adult',
            'political', 'racist', 'hate', 'violence', 'death', 'suicide',
            'drug', 'alcohol', 'drunk', 'controversial', 'offensive'
        ]

        if any(keyword in title for keyword in inappropriate_keywords):
            return False

        # Prefer shorter, clearer titles (likely better memes)
        if len(title) > 200:
            return False

        # Check if it's a proper meme (has ups/score if available)
        ups = meme.get('ups', 0)
        if ups < 10:  # Filter low-quality memes
            return False

        return True

    async def _generate_concept_image(self, scene: Scene, scene_index: int) -> Optional[GeneratedVisual]:
        """Generate concept visualization using DALL-E 3"""
        try:
            # Create sophisticated prompt for concept illustration
            concept_prompt = self._create_concept_prompt(scene)

            response = await self.openai_client.images.generate(
                model="dall-e-2",  # Faster
                prompt=concept_prompt,
                size="512x512",     # Smaller for speed
                n=1
            )

            image_url = response.data[0].url
            image_path = await self._download_and_save_image(
                image_url,
                f"concept_{scene_index}.png"
            )

            # Apply Fireship-style branding
            branded_path = await self._apply_fireship_branding(image_path)

            return GeneratedVisual(
                path=branded_path,
                style=VisualStyle.TECH_ILLUSTRATION,
                relevance_score=0.8,
                description=f"Concept: {scene.content[:50]}...",
                duration_hint=scene.duration_hint * 0.7
            )

        except Exception as e:
            console.print(f"[yellow]Concept generation failed: {e}[/yellow]")
            return await self._create_fallback_visual(scene, scene_index)

    async def _generate_code_visualization(self, scene: Scene, scene_index: int) -> Optional[GeneratedVisual]:
        """Generate code-focused visualization"""
        try:
            # Create code-specific prompt
            code_prompt = self._create_code_prompt(scene)

            response = await self.openai_client.images.generate(
                model="dall-e-3",
                prompt=code_prompt,
                size="1792x1024",
                quality="hd",
                style="natural",
                n=1
            )

            image_url = response.data[0].url
            image_path = await self._download_and_save_image(
                image_url,
                f"code_{scene_index}.png"
            )

            # Apply code-specific styling
            styled_path = await self._apply_code_styling(image_path)

            return GeneratedVisual(
                path=styled_path,
                style=VisualStyle.CODE_VISUALIZATION,
                relevance_score=0.9,
                description=f"Code viz: {scene.content[:50]}...",
                duration_hint=scene.duration_hint * 0.8
            )

        except Exception as e:
            console.print(f"[yellow]Code visualization failed: {e}[/yellow]")
            return None

    def _create_meme_prompt(self, scene: Scene) -> str:
        """Create DALL-E prompt for meme generation"""
        keywords_str = ", ".join(scene.keywords[:3])

        meme_prompts = [
            f"A humorous internet meme about {keywords_str}, programming humor, relatable developer struggles, cartoon style, bright colors, text overlay space",
            f"Funny meme template featuring {keywords_str}, developer life, coding problems, meme format with clear areas for text",
            f"Internet meme style illustration about {keywords_str}, programming jokes, tech humor, social media friendly format"
        ]

        return random.choice(meme_prompts)

    def _create_concept_prompt(self, scene: Scene) -> str:
        """Create DALL-E prompt for concept illustration"""
        keywords_str = ", ".join(scene.keywords[:5])

        style_prompts = {
            "tech_focused": f"Modern technical illustration of {keywords_str}, clean design, tech aesthetic, gradients, minimal style",
            "abstract": f"Abstract visualization of {keywords_str}, geometric shapes, modern art, tech colors, conceptual design",
            "diagram": f"Professional diagram showing {keywords_str}, infographic style, clean layout, corporate design"
        }

        prompt_key = scene.visual_style if scene.visual_style in style_prompts else "tech_focused"
        return style_prompts[prompt_key]

    def _create_code_prompt(self, scene: Scene) -> str:
        """Create DALL-E prompt for code visualization"""
        keywords_str = ", ".join(scene.keywords[:3])

        return f"Code editor screenshot showing {keywords_str}, syntax highlighting, dark theme, programming environment, clean code, modern IDE interface"

    async def _download_and_save_image(self, url: str, filename: str) -> str:
        """Download image from URL and save locally with caching"""

        # Check cache first
        cache_key = url
        if cache_key in self.image_cache:
            cached_path = self.image_cache[cache_key]
            if Path(cached_path).exists():
                # Copy to new location with requested filename
                new_path = self.temp_dir / filename
                import shutil
                shutil.copy2(cached_path, new_path)
                return str(new_path)

        # Download new image
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(url)
                response.raise_for_status()

                # Save to cache
                cache_filename = f"cached_{hash(url) % 10000}.jpg"
                cache_path = self.cache_dir / cache_filename

                with open(cache_path, "wb") as f:
                    f.write(response.content)

                # Save to requested location
                image_path = self.temp_dir / filename
                with open(image_path, "wb") as f:
                    f.write(response.content)

                # Update cache
                self.image_cache[cache_key] = str(cache_path)

                return str(image_path)

        except Exception as e:
            raise Exception(f"Failed to download {url}: {e}")

    async def _apply_fireship_branding(self, image_path: str) -> str:
        """Apply Fireship-style branding to image"""
        try:
            img = Image.open(image_path)

            # Create overlay with brand colors
            overlay = Image.new('RGBA', img.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)

            # Add subtle gradient overlay
            gradient = self._create_gradient_overlay(img.size)
            img = Image.alpha_composite(img.convert('RGBA'), gradient)

            # Add corner accent
            accent_color = self.brand_colors["primary"]
            self._add_corner_accent(draw, img.size, accent_color)

            # Apply overlay
            img = Image.alpha_composite(img, overlay)

            # Save branded version
            branded_path = image_path.replace('.png', '_branded.png')
            img.convert('RGB').save(branded_path, 'PNG', quality=95)

            return branded_path

        except Exception as e:
            console.print(f"[yellow]Branding failed: {e}[/yellow]")
            return image_path

    async def _apply_meme_styling(self, image_path: str) -> str:
        """Apply meme-specific styling"""
        try:
            img = Image.open(image_path)

            # Enhance contrast for meme readability
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(1.2)

            # Add slight blur for depth
            img = img.filter(ImageFilter.UnsharpMask(
                radius=1, percent=120, threshold=3))

            # Save processed version
            processed_path = image_path.replace('.png', '_meme.png')
            img.save(processed_path, 'PNG', quality=90)

            return processed_path

        except Exception as e:
            console.print(f"[yellow]Meme styling failed: {e}[/yellow]")
            return image_path

    async def _apply_code_styling(self, image_path: str) -> str:
        """Apply code-specific styling"""
        try:
            img = Image.open(image_path)

            # Add terminal/IDE-like border
            border_size = 20
            bordered = Image.new('RGB',
                                 (img.width + border_size*2,
                                  img.height + border_size*2),
                                 self.brand_colors["dark"])
            bordered.paste(img, (border_size, border_size))

            # Save styled version
            styled_path = image_path.replace('.png', '_code.png')
            bordered.save(styled_path, 'PNG', quality=95)

            return styled_path

        except Exception as e:
            console.print(f"[yellow]Code styling failed: {e}[/yellow]")
            return image_path

    def _create_gradient_overlay(self, size: Tuple[int, int]) -> Image.Image:
        """Create gradient overlay for branding"""
        gradient = Image.new('RGBA', size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(gradient)

        # Create subtle gradient from corner
        for i in range(size[0] // 4):
            alpha = int(30 * (1 - i / (size[0] // 4)))
            color = (*self._hex_to_rgb(self.brand_colors["primary"]), alpha)
            draw.rectangle([0, 0, i*4, size[1]], fill=color)

        return gradient

    def _add_corner_accent(self, draw: ImageDraw.Draw, size: Tuple[int, int], color: str) -> None:
        """Add corner accent element"""
        accent_size = min(size) // 10
        rgb_color = self._hex_to_rgb(color)

        # Top right corner triangle
        points = [
            (size[0] - accent_size, 0),
            (size[0], 0),
            (size[0], accent_size)
        ]
        draw.polygon(points, fill=rgb_color)

    def _hex_to_rgb(self, hex_color: str) -> Tuple[int, int, int]:
        """Convert hex color to RGB tuple"""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

    async def _create_fallback_meme(self, scene: Scene, scene_index: int) -> GeneratedVisual:
        """Create fallback meme using local generation"""
        try:
            # Create simple meme with text
            img = Image.new('RGB', (800, 600), self.brand_colors["dark"])
            draw = ImageDraw.Draw(img)

            # Try to load a nice font
            try:
                font = ImageFont.truetype("Arial", 36)
                small_font = ImageFont.truetype("Arial", 24)
            except:
                font = ImageFont.load_default()
                small_font = font

            # Add meme text
            meme_text = f"When {scene.keywords[0] if scene.keywords else 'coding'}"
            draw.text((400, 200), meme_text, font=font,
                      fill="white", anchor="mm")

            bottom_text = "Goes exactly as planned"
            draw.text((400, 450), bottom_text, font=font,
                      fill="white", anchor="mm")

            # Save fallback meme
            fallback_path = self.temp_dir / f"fallback_meme_{scene_index}.png"
            img.save(fallback_path, 'PNG')

            return GeneratedVisual(
                path=str(fallback_path),
                style=VisualStyle.MEME,
                relevance_score=0.5,
                description="Fallback meme",
                duration_hint=2.0
            )

        except Exception as e:
            console.print(f"[red]Fallback meme creation failed: {e}[/red]")
            return None

    async def _create_fallback_visual(self, scene: Scene, scene_index: int) -> GeneratedVisual:
        """Create fallback visual when AI generation fails"""
        try:
            # Create gradient background with text
            img = Image.new('RGB', (1792, 1024), self.brand_colors["dark"])

            # Create gradient
            for y in range(img.height):
                # Gradient from dark to lighter
                r = int(44 + (y / img.height) * 50)
                g = int(62 + (y / img.height) * 30)
                b = int(80 + (y / img.height) * 20)

                for x in range(img.width):
                    img.putpixel((x, y), (r, g, b))

            draw = ImageDraw.Draw(img)

            # Add scene content as overlay
            try:
                font = ImageFont.truetype("Arial", 48)
            except:
                font = ImageFont.load_default()

            # Wrap text
            words = scene.content.split()
            lines = []
            current_line = []

            for word in words:
                current_line.append(word)
                if len(' '.join(current_line)) > 40:  # Approximate character limit
                    lines.append(' '.join(current_line[:-1]))
                    current_line = [word]

            if current_line:
                lines.append(' '.join(current_line))

            # Draw text lines
            start_y = img.height // 2 - (len(lines) * 30)
            for i, line in enumerate(lines):
                draw.text((img.width // 2, start_y + i * 60),
                          line, font=font, fill="white", anchor="mm")

            # Save fallback
            fallback_path = self.temp_dir / f"fallback_{scene_index}.png"
            img.save(fallback_path, 'PNG')

            return GeneratedVisual(
                path=str(fallback_path),
                style=VisualStyle.ABSTRACT_CONCEPT,
                relevance_score=0.6,
                description="Fallback visual",
                duration_hint=scene.duration_hint
            )

        except Exception as e:
            console.print(f"[red]Fallback visual creation failed: {e}[/red]")
            return None

    async def _generate_supplementary_visual(self, scene: Scene, scene_index: int) -> Optional[GeneratedVisual]:
        """Generate additional visual for longer scenes"""
        # For now, create a simple transition visual
        return await self._create_transition_visual(scene, scene_index)

    async def _create_transition_visual(self, scene: Scene, scene_index: int) -> GeneratedVisual:
        """Create transition visual between scenes"""
        img = Image.new('RGB', (1792, 1024), self.brand_colors["primary"])

        # Add animated-style elements
        draw = ImageDraw.Draw(img)

        # Add geometric shapes for visual interest
        for i in range(10):
            x = random.randint(0, img.width)
            y = random.randint(0, img.height)
            size = random.randint(20, 100)
            color = random.choice(list(self.brand_colors.values()))
            rgb_color = self._hex_to_rgb(color)

            draw.ellipse([x-size, y-size, x+size, y+size], fill=rgb_color)

        transition_path = self.temp_dir / f"transition_{scene_index}.png"
        img.save(transition_path, 'PNG')

        return GeneratedVisual(
            path=str(transition_path),
            style=VisualStyle.ABSTRACT_CONCEPT,
            relevance_score=0.3,
            description="Transition visual",
            duration_hint=1.0
        )

    async def generate_memes_for_text(self, text: str, count: int = 20, duration_each: float = 12.0) -> List[GeneratedVisual]:
        """Generate strategically diverse meme visuals with zero repetition."""
        console.print(
            f"[cyan]🎨 Generating {count} strategically diverse memes...[/cyan]")

        # Reset tracking for new video
        self.meme_strategy_engine.reset_tracking()

        # Generate strategic meme plan
        meme_strategies = await self.meme_strategy_engine.generate_strategic_memes(text, count)

        # Convert strategies to actual meme visuals
        memes: List[GeneratedVisual] = []

        for i, strategy in enumerate(meme_strategies):
            try:
                # Check cache first
                cache_key = f"{strategy.template}_{strategy.top_text}_{strategy.bottom_text}"
                cached_meme = self.cache_manager.get_cached_meme(cache_key, i)

                if cached_meme:
                    visual = GeneratedVisual(
                        path=cached_meme,
                        style=VisualStyle.MEME,
                        relevance_score=strategy.relevance_score,
                        description=f"{strategy.template}: {strategy.concept}",
                        duration_hint=duration_each
                    )
                    memes.append(visual)
                    continue

                # Generate new meme using strategy
                meme_url = self._create_memegen_url(
                    strategy.template,
                    strategy.top_text,
                    strategy.bottom_text
                )

                console.print(
                    f"[dim cyan]🎯 Strategy {i+1}: {strategy.template} - '{strategy.top_text}' / '{strategy.bottom_text}'[/dim cyan]")

                # Download the meme
                async with httpx.AsyncClient(timeout=15.0) as client:
                    response = await client.get(meme_url)

                    if response.status_code == 200:
                        image_path = await self._download_and_save_image(
                            meme_url,
                            f"strategic_meme_{i}_{strategy.template}.jpg"
                        )

                        if Path(image_path).exists() and Path(image_path).stat().st_size > 1000:
                            processed_path = await self._apply_meme_styling(image_path)

                            # Cache the strategic meme
                            meme_metadata = {
                                "template": strategy.template,
                                "top_text": strategy.top_text,
                                "bottom_text": strategy.bottom_text,
                                "concept": strategy.concept,
                                "relevance_score": strategy.relevance_score,
                                "url": meme_url
                            }
                            self.cache_manager.cache_meme_asset(
                                cache_key, processed_path, i, meme_metadata)

                            visual = GeneratedVisual(
                                path=processed_path,
                                style=VisualStyle.MEME,
                                relevance_score=strategy.relevance_score,
                                description=f"{strategy.template}: {strategy.concept}",
                                duration_hint=duration_each
                            )
                            memes.append(visual)
                            console.print(
                                f"[green]✅ Generated strategic meme {i+1}: {strategy.template}[/green]")

            except Exception as e:
                console.print(f"[yellow]Strategy {i+1} failed: {e}[/yellow]")
                # Create fallback meme with unique template
                try:
                    fallback = await self._create_strategic_fallback_meme(strategy, i, duration_each)
                    if fallback:
                        memes.append(fallback)
                except Exception:
                    continue  # Skip if everything fails

        # Display diversity stats
        stats = self.meme_strategy_engine.get_diversity_stats()
        console.print(
            f"[blue]📊 Diversity: {stats['unique_templates']} unique templates, {stats['unique_concepts']} concepts[/blue]")

        console.print(
            f"[green]Generated {len(memes)} strategically diverse memes![/green]")
        return memes[:count]

    async def _create_strategic_fallback_meme(self, strategy, index: int, duration: float) -> Optional[GeneratedVisual]:
        """Create fallback meme when strategic generation fails"""
        try:
            # Create simple fallback image with text overlay
            fallback_path = self.temp_dir / \
                f"fallback_meme_{index}_{strategy.template}.jpg"

            # Create a simple colored background
            from PIL import Image, ImageDraw, ImageFont

            # Create image
            img = Image.new('RGB', (800, 600), color=(44, 62, 80))
            draw = ImageDraw.Draw(img)

            # Try to get a font
            try:
                font = ImageFont.truetype("Arial", 48)
                small_font = ImageFont.truetype("Arial", 36)
            except OSError:
                font = ImageFont.load_default()
                small_font = ImageFont.load_default()

            # Draw meme text
            top_text = strategy.top_text.upper()
            bottom_text = strategy.bottom_text.upper()

            # Draw top text
            bbox = draw.textbbox((0, 0), top_text, font=font)
            text_width = bbox[2] - bbox[0]
            draw.text(((800 - text_width) // 2, 50),
                      top_text, fill='white', font=font)

            # Draw bottom text
            if bottom_text:
                bbox = draw.textbbox((0, 0), bottom_text, font=font)
                text_width = bbox[2] - bbox[0]
                draw.text(((800 - text_width) // 2, 500),
                          bottom_text, fill='white', font=font)

            # Draw template name
            template_text = f"Template: {strategy.template}"
            draw.text((10, 10), template_text, fill='yellow', font=small_font)

            # Save fallback image
            img.save(str(fallback_path), 'JPEG')

            return GeneratedVisual(
                path=str(fallback_path),
                style=VisualStyle.MEME,
                relevance_score=0.6,
                description=f"Fallback: {strategy.concept}",
                duration_hint=duration
            )

        except Exception as e:
            console.print(f"[red]Fallback meme creation failed: {e}[/red]")
            return None

    def _split_text_into_chunks(self, text: str, count: int) -> List[str]:
        """Split text into meaningful chunks for meme generation"""
        sentences = text.replace('\n', ' ').split('. ')
        if len(sentences) <= count:
            return sentences + [''] * (count - len(sentences))

        chunk_size = max(1, len(sentences) // count)
        chunks = []
        for i in range(0, len(sentences), chunk_size):
            chunk = '. '.join(sentences[i:i + chunk_size])
            chunks.append(chunk)

        return chunks[:count]

    async def _extract_keywords_from_text(self, text: str) -> List[str]:
        """Extract relevant keywords from text using simple NLP"""
        # Tech/work related keywords
        tech_keywords = [
            'javascript', 'python', 'react', 'code', 'programming', 'developer',
            'bug', 'error', 'api', 'database', 'server', 'frontend', 'backend',
            'ai', 'machine learning', 'algorithm', 'framework', 'library',
            'deployment', 'testing', 'debug', 'github', 'productivity',
            'work', 'deadline', 'meeting', 'project', 'team', 'management'
        ]

        text_lower = text.lower()
        found_keywords = [kw for kw in tech_keywords if kw in text_lower]

        # Add some common concepts
        if any(word in text_lower for word in ['time', 'fast', 'quick', 'speed']):
            found_keywords.append('efficiency')
        if any(word in text_lower for word in ['difficult', 'hard', 'complex']):
            found_keywords.append('complexity')
        if any(word in text_lower for word in ['simple', 'easy']):
            found_keywords.append('simplicity')

        return found_keywords[:10]

    async def _create_simple_custom_meme(self, keywords: List[str], index: int, duration: float) -> Optional[GeneratedVisual]:
        """Create a simple custom meme as fallback"""
        try:
            # Predefined meme combinations for common tech scenarios
            meme_options = [
                ("drake", "Complex solution", "Simple solution that works"),
                ("fry", "Not sure if feature", "Or bug"),
                ("both", "Good documentation", "Why not both?"),
                ("buzz", "Bugs", "Bugs everywhere"),
                ("pigeon", "Is this", "A feature?"),
                ("woman_yelling_at_cat", "Me explaining the bug",
                 "The code working fine"),
                ("expanding_brain", "Copy paste", "Understanding the code"),
                ("distracted_boyfriend", "New framework", "Stable old framework")
            ]

            # Select based on index for variety
            template, top_text, bottom_text = meme_options[index % len(
                meme_options)]

            # Customize based on keywords if available
            if keywords:
                if 'javascript' in keywords:
                    top_text = top_text.replace('bug', 'JS quirk')
                elif 'python' in keywords:
                    top_text = top_text.replace('Complex', 'Pythonic')
                elif 'ai' in keywords or 'machine learning' in keywords:
                    top_text = top_text.replace('solution', 'AI model')

            meme_url = self._create_memegen_url(
                template, top_text, bottom_text)

            # Download the meme
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(meme_url)
                if response.status_code == 200:
                    image_path = await self._download_and_save_image(
                        meme_url, f"simple_meme_{index}.jpg"
                    )

                    if Path(image_path).exists():
                        processed_path = await self._apply_meme_styling(image_path)
                        return GeneratedVisual(
                            path=processed_path,
                            style=VisualStyle.MEME,
                            relevance_score=0.7,
                            description=f"Simple: {top_text[:20]}...",
                            duration_hint=duration
                        )

        except Exception as e:
            console.print(f"[yellow]Simple meme creation failed: {e}[/yellow]")

        return None

    def cleanup(self) -> None:
        """Clean up temporary visual files"""
        import shutil
        try:
            shutil.rmtree(self.temp_dir)
        except Exception as e:
            console.print(
                f"[yellow]Warning: Could not clean up visual temp files: {e}[/yellow]")
