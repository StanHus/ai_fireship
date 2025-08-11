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
        """Fetch a relevant meme from Reddit via meme-api.com"""
        try:
            console.print(f"[cyan]🔍 Fetching relevant SFW memes...[/cyan]")

            # Use the fast meme API for programming memes
            if any(keyword in ['javascript', 'python', 'code', 'programming', 'bug', 'error'] for keyword in scene.keywords):
                subreddit = "ProgrammerHumor"
            else:
                subreddit = "wholesomememes"  # Changed from dankmemes to avoid NSFW

            # Try to get multiple memes from the API for better selection
            async with httpx.AsyncClient(timeout=15.0) as client:
                response = await client.get(f"https://meme-api.com/gimme/{subreddit}/10")  # Fetch 10 for better filtering

                if response.status_code == 200:
                    data = response.json()
                    memes = data.get("memes", [])
                    
                    # Enhanced filtering for SFW and relevant memes
                    sfw_memes = [m for m in memes if not m.get("nsfw", False) and self._is_meme_appropriate(m)]
                    
                    if sfw_memes:
                        # Pick the most relevant based on title matching keywords
                        best_meme = self._select_most_relevant_meme(sfw_memes, scene.keywords)
                        meme_url = best_meme.get("url")
                        meme_title = best_meme.get("title", "Unknown")
                        console.print(f"[dim cyan]Selected from {len(sfw_memes)} SFW memes: {meme_title[:30]}...[/dim cyan]")
                    elif not data.get("nsfw", False):  # Single meme fallback
                        meme_url = data.get("url")
                        meme_title = data.get("title", "Unknown")
                    else:
                        meme_url = None
                        meme_title = None

                    if meme_url:
                        try:
                            image_path = await self._download_and_save_image(
                                meme_url,
                                f"reddit_meme_{scene_index}.jpg"
                            )

                            # Verify image was downloaded successfully
                            if Path(image_path).exists() and Path(image_path).stat().st_size > 1000:
                                processed_path = await self._apply_meme_styling(image_path)

                                console.print(
                                    f"[green]✅ Found relevant SFW meme: {meme_title}[/green]")

                                return GeneratedVisual(
                                    path=processed_path,
                                    style=VisualStyle.MEME,
                                    relevance_score=scene.meme_opportunity * 1.3,  # High bonus for real memes
                                    description=f"Reddit: {meme_title[:30]}...",
                                    duration_hint=min(
                                        3.0, scene.duration_hint * 0.4)
                                )

                        except Exception as e:
                            console.print(
                                f"[yellow]Failed to download Reddit meme: {e}[/yellow]")

        except Exception as e:
            console.print(f"[yellow]Reddit meme fetch failed: {e}[/yellow]")

        return None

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
        """Generate a list of meme visuals matched to the text context.
        Tries Reddit meme API in batch, falls back to local fallback memes.
        """
        memes: List[GeneratedVisual] = []

        # Attempt batch fetch from ProgrammerHumor
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(f"https://meme-api.com/gimme/ProgrammerHumor/{max(1, count)}")
                if resp.status_code == 200:
                    data = resp.json()
                    items = data.get("memes") or []
                    for i, item in enumerate(items[:count]):
                        url = item.get("url")
                        title = item.get("title", "Meme")
                        if not url:
                            continue
                        try:
                            img_path = await self._download_and_save_image(url, f"reddit_batch_{i}.jpg")
                            if Path(img_path).exists() and Path(img_path).stat().st_size > 1000:
                                processed = await self._apply_meme_styling(img_path)
                                memes.append(GeneratedVisual(
                                    path=processed,
                                    style=VisualStyle.MEME,
                                    relevance_score=0.8,
                                    description=f"Reddit: {title[:40]}...",
                                    duration_hint=duration_each,
                                ))
                        except Exception as e:
                            console.print(f"[dim yellow]Skip meme due to download error: {e}[/dim yellow]")
        except Exception as e:
            console.print(f"[yellow]Batch Reddit meme fetch failed: {e}[/yellow]")

        # Top up with fallback memes if needed
        while len(memes) < count:
            try:
                idx = len(memes)
                # Synthetic Scene solely to reuse fallback meme generator
                synthetic_scene = Scene(
                    content=text,
                    scene_type=SceneType.EXPLANATION,
                    keywords=[],
                    emotional_tone="humorous",
                    visual_style="meme_heavy",
                    duration_hint=duration_each,
                    meme_opportunity=0.7,
                    voice_emphasis=[],
                    transition_style="cut",
                )
                fb = await self._create_fallback_meme(synthetic_scene, idx)
                if fb:
                    fb.duration_hint = duration_each
                    memes.append(fb)
                else:
                    break
            except Exception:
                break

        return memes[:count]

    def cleanup(self) -> None:
        """Clean up temporary visual files"""
        import shutil
        try:
            shutil.rmtree(self.temp_dir)
        except Exception as e:
            console.print(
                f"[yellow]Warning: Could not clean up visual temp files: {e}[/yellow]")
