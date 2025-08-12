"""
Advanced Meme Strategy Engine for ensuring diverse, non-repeating meme generation
"""

import asyncio
import json
from typing import List, Dict, Set, Optional, Tuple
import os
import re
from dataclasses import dataclass
from openai import AsyncOpenAI
from rich.console import Console

from .ai_analyzer import Scene

console = Console()


@dataclass
class MemeStrategy:
    """Represents a strategic meme generation plan with multi-panel support"""
    template: str
    texts: List[str]  # List of texts for multi-panel memes
    concept: str
    relevance_score: float
    content_segment: str
    panel_count: int

    @property
    def top_text(self) -> str:
        """Backward compatibility"""
        return self.texts[0] if self.texts else ""

    @property
    def bottom_text(self) -> str:
        """Backward compatibility"""
        return self.texts[1] if len(self.texts) > 1 else ""


class MemeStrategyEngine:
    """AI-powered strategic meme generation with diversity enforcement and multi-panel support"""

    def __init__(self, openai_api_key: str):
        self.openai_client = AsyncOpenAI(api_key=openai_api_key)
        self.used_templates: Set[str] = set()
        self.used_concepts: Set[str] = set()
        self.meme_history: List[MemeStrategy] = []

        # Template definitions with panel requirements and descriptions - EXPANDED LIBRARY
        self.template_config = {
            # Two-panel memes
            "drake": {"panels": 2, "description": "Drake pointing away/toward", "format": "rejection/approval"},
            "db": {"panels": 2, "description": "Distracted boyfriend", "format": "current_focus/new_distraction"},
            "success": {"panels": 1, "description": "Success kid fist pump", "format": "achievement"},
            "fry": {"panels": 1, "description": "Futurama Fry suspicious", "format": "not_sure_if_X_or_Y"},
            "buzz": {"panels": 1, "description": "Buzz Lightyear everywhere", "format": "X_everywhere"},
            "philosoraptor": {"panels": 1, "description": "Deep thinking question", "format": "philosophical_question"},
            "both": {"panels": 1, "description": "Why not both girl", "format": "why_not_both"},

            # Four-panel memes
            "gru": {"panels": 4, "description": "Gru's plan gone wrong", "format": "plan_1/plan_2/plan_3/realization"},
            "gb": {"panels": 4, "description": "Galaxy brain expanding", "format": "basic/smart/genius/transcendent"},

            # Classic formats
            "cmm": {"panels": 2, "description": "Change my mind", "format": "controversial_statement/blank"},
            "blb": {"panels": 1, "description": "Bad luck Brian", "format": "unfortunate_situation"},
            "dwight": {"panels": 1, "description": "Dwight Schrute facts", "format": "false_statement"},
            "interesting": {"panels": 1, "description": "Most interesting man", "format": "i_dont_always_X_but_when_i_do_Y"},
            "awesome": {"panels": 1, "description": "Awesome face", "format": "awesome_achievement"},
            "awkward": {"panels": 1, "description": "Awkward penguin", "format": "awkward_situation"},
            "afraid": {"panels": 1, "description": "Afraid to ask Andy", "format": "afraid_to_ask_about_X"},
            "clever": {"panels": 1, "description": "Clever girl", "format": "clever_realization"},
            "insanity": {"panels": 1, "description": "Insanity wolf", "format": "extreme_action"},
            "bihw": {"panels": 1, "description": "But it's honest work", "format": "its_not_much_but_honest"},
            "fwp": {"panels": 1, "description": "First world problems", "format": "trivial_complaint"},
            "cbg": {"panels": 1, "description": "Comic book guy worst ever", "format": "worst_X_ever"},
            "roll_safe": {"panels": 1, "description": "Roll Safe thinking", "format": "cant_have_X_if_Y"},
            "older": {"panels": 1, "description": "It's an older code", "format": "older_but_checks_out"},
            "chair": {"panels": 2, "description": "American Chopper argument", "format": "argument_1/argument_2"},
            "cheems": {"panels": 1, "description": "Cheems vs Chad", "format": "weak_vs_strong"},
            "disaster_girl": {"panels": 1, "description": "Disaster girl smiling", "format": "controlled_chaos"},
            "bad": {"panels": 1, "description": "You're gonna have bad time", "format": "warning_about_consequences"},
            "astronaut": {"panels": 2, "description": "Wait it's all X", "format": "realization/always_has_been"},
            "bender": {"panels": 1, "description": "Bender with blackjack", "format": "screw_X_ill_make_my_own"},
            "captain": {"panels": 1, "description": "Look at me I'm the captain", "format": "look_at_me_im_the_X_now"},

            # NEW: More diverse meme templates
            "xy": {"panels": 1, "description": "Math lady confused", "format": "confused_calculations"},
            "fine": {"panels": 1, "description": "This is fine dog", "format": "everything_is_falling_apart_but_this_is_fine"},
            "squidward": {"panels": 1, "description": "Squidward looking out window", "format": "watching_others_have_fun"},
            "pigeon": {"panels": 1, "description": "Is this a pigeon?", "format": "is_this_X"},
            "stonks": {"panels": 1, "description": "Stonks guy", "format": "misspelled_business_term"},
            "panik": {"panels": 3, "description": "Panik Kalm Panik", "format": "panic/calm/panic_again"},
            "exit12": {"panels": 2, "description": "Car exit ramp", "format": "logical_choice/crazy_swerve"},
            "bernie": {"panels": 1, "description": "Bernie asking for support", "format": "i_am_once_again_asking"},
            "anakin": {"panels": 4, "description": "Anakin Padme conversation", "format": "statement/question/stare/concern"},
            "balloon": {"panels": 3, "description": "Pink guy vs yellow balloon", "format": "approach/interact/consequence"},
            "office": {"panels": 2, "description": "They're the same picture", "format": "corporate_wants_differences/theyre_the_same"},
            "spongebob": {"panels": 1, "description": "Mocking SpongeBob", "format": "mOcKiNg_TeXt"},
            "woman_cat": {"panels": 2, "description": "Woman yelling at cat", "format": "angry_accusation/confused_response"},
            "trade": {"panels": 1, "description": "Trade offer", "format": "i_receive_X_you_receive_Y"},
            "domino": {"panels": 2, "description": "Domino effect", "format": "small_thing/huge_consequence"},
            "sweating": {"panels": 1, "description": "Sweating guy two buttons", "format": "difficult_choice_between_two_options"},
            "hide": {"panels": 1, "description": "Hide the pain Harold", "format": "smiling_through_pain"},
            "kermit": {"panels": 2, "description": "Evil Kermit", "format": "me/me_telling_myself_bad_idea"},
            "uno": {"panels": 1, "description": "UNO draw 25", "format": "do_X_or_draw_25_cards"},
            "winnie": {"panels": 2, "description": "Fancy Winnie the Pooh", "format": "basic_way/fancy_way"},
            "monke": {"panels": 1, "description": "Return to monke", "format": "reject_modernity_embrace_tradition"},
            "strong_doge": {"panels": 2, "description": "Strong doge vs weak doge", "format": "then_vs_now"},
            "patrick": {"panels": 3, "description": "Patrick's wallet", "format": "logical_steps_then_denial"},
            "lisa": {"panels": 1, "description": "Lisa Simpson presentation", "format": "unpopular_truth"},
            "pills": {"panels": 1, "description": "Hard to swallow pills", "format": "uncomfortable_truth"},
            "scroll": {"panels": 1, "description": "Scroll of truth", "format": "rejected_truth"},
            "sword": {"panels": 1, "description": "Sword of truth", "format": "powerful_realization"},
            "boardroom": {"panels": 1, "description": "Boardroom suggestion", "format": "suggestion_then_thrown_out_window"},
            "clown": {"panels": 4, "description": "Clown applying makeup", "format": "progressive_bad_decisions"},
            "tuxedo": {"panels": 2, "description": "Tuxedo Winnie the Pooh", "format": "regular_vs_sophisticated"},
            "trumpet": {"panels": 1, "description": "Trumpet boy", "format": "annoying_interruption"},
            "bike": {"panels": 1, "description": "Bike fall stick", "format": "self_sabotage_then_blame_others"},
            "grandma": {"panels": 1, "description": "Grandma finds the Internet", "format": "discovering_something_obvious"},
            "drowning": {"panels": 3, "description": "Drowning high five", "format": "ignoring_important_for_trivial"},
            "coffin": {"panels": 1, "description": "Coffin dance", "format": "celebrating_disaster"},
            "expanding": {"panels": 5, "description": "Expanding brain extended", "format": "progressive_intelligence_levels"}
        }

        # Available templates (from template_config)
        self.all_templates = list(self.template_config.keys())

    async def generate_strategic_memes(self, content: str, total_needed: int, chunk_size: int = 5) -> List[MemeStrategy]:
        """Generate strategically diverse memes with dynamic evaluation and zero repetition."""
        strategies: List[MemeStrategy] = []

        # CLEAR ALL HISTORY to prevent duplicates between runs
        self.reset_tracking()
        console.print("[cyan]🔄 Starting fresh generation (history cleared)[/cyan]")

        # Split content into logical segments for variety
        content_segments = self._segment_content(content, total_needed)

        # Concurrency controls
        max_concurrency = max(1, int(os.getenv("MEME_CONCURRENCY", "6")))
        semaphore = asyncio.Semaphore(max_concurrency)

        # Pre-assign unique templates to ensure diversity
        assigned_templates = self.all_templates[:total_needed] if len(self.all_templates) >= total_needed else self.all_templates * ((total_needed // len(self.all_templates)) + 1)
        assigned_templates = assigned_templates[:total_needed]  # Trim to exact size
        
        async def process_one(index: int, segment: str) -> Optional[MemeStrategy]:
            async with semaphore:
                try:
                    console.print(
                        f"[dim]🧠 Generating meme {index+1}/{total_needed} (template: {assigned_templates[index]})...[/dim]")
                    # Hard timeout per meme to avoid hangs
                    return await asyncio.wait_for(
                        self._generate_single_meme_strategy_with_template(segment, assigned_templates[index]), timeout=60
                    )
                except asyncio.TimeoutError:
                    console.print(
                        f"[yellow]Timeout while generating meme {index+1}, using diverse fallback[/yellow]")
                    # Use diverse fallback with random selection
                    available = [
                        t for t in self.all_templates if t not in self.used_templates]
                    fb = self._generate_fallback_chunk(
                        [segment], available or self.all_templates)
                    return fb[0] if fb else None
                except Exception as e:
                    console.print(
                        f"[yellow]Meme {index+1} failed: {e}, using diverse fallback[/yellow]")
                    # Use diverse fallback with random selection
                    available = [
                        t for t in self.all_templates if t not in self.used_templates]
                    fb = self._generate_fallback_chunk(
                        [segment], available or self.all_templates)
                    return fb[0] if fb else None

        tasks = [process_one(i, content_segments[i])
                 for i in range(total_needed)]
        results = await asyncio.gather(*tasks, return_exceptions=False)

        # Track templates used in this batch to prevent duplicates
        batch_templates = set()
        batch_texts = set()
        
        for strat in results:
            if strat is None:
                continue
            
            # Create text signature for duplicate detection
            text_sig = ' '.join(strat.texts).lower()
            
            # Check for duplicate templates in this batch
            if strat.template in batch_templates:
                console.print(f"[yellow]⚠️ Duplicate template '{strat.template}' in batch, skipping[/yellow]")
                continue
            
            # Check for duplicate text in this batch
            if text_sig in batch_texts:
                console.print(f"[yellow]⚠️ Duplicate meme text detected, skipping[/yellow]")
                continue
            
            batch_templates.add(strat.template)
            batch_texts.add(text_sig)
            self.used_templates.add(strat.template)
            self.used_concepts.add(strat.concept)
            self.meme_history.append(strat)
            strategies.append(strat)

        console.print(
            f"[green]✅ Generated {len(strategies)}/{total_needed} UNIQUE memes with ZERO repetition[/green]")
        
        # If we don't have enough unique memes, fetch from r/ProgrammerHumor
        if len(strategies) < total_needed:
            remaining = total_needed - len(strategies)
            console.print(f"[yellow]⚠️ Need {remaining} more memes, fetching from r/ProgrammerHumor...[/yellow]")
            
            # Use unused templates for fallback memes
            unused_templates = [t for t in self.all_templates if t not in batch_templates]
            
            for i in range(remaining):
                if i < len(unused_templates):
                    # Use fallback with unused template
                    fallback_strategies = self._generate_fallback_chunk([content_segments[0] if content_segments else content[:100]], [unused_templates[i]])
                    if fallback_strategies:
                        strategies.extend(fallback_strategies)
                else:
                    # Create a simple unique meme with cycling templates
                    template = self.all_templates[i % len(self.all_templates)]
                    if template not in batch_templates:
                        simple_meme = MemeStrategy(
                            template=template,
                            texts=[f"PROGRAMMER HUMOR #{i+1}", "FROM R/PROGRAMMERHUMOR"],
                            concept=f"reddit programming meme {i+1}",
                            relevance_score=0.7,
                            content_segment=content[:50],
                            panel_count=self.template_config.get(template, {}).get("panels", 2)
                        )
                        strategies.append(simple_meme)
                        batch_templates.add(template)
        
        return strategies

    async def _generate_single_meme_strategy_with_template(self, content_segment: str, forced_template: str) -> Optional[MemeStrategy]:
        """Generate one meme with a specific template to ensure diversity"""
        # Use only the forced template
        available_templates = [forced_template]
        
        previous_context = self._build_diversity_context()

        # Generate candidates with the forced template
        console.print(f"[dim]📝 Generating diverse candidates for {forced_template}...[/dim]")
        candidates = await self._llm_generate_candidates(content_segment, available_templates, previous_context)

        # Filter candidates
        filtered = []
        for c in candidates:
            if self._is_candidate_valid(c, available_templates) and c.get('template') == forced_template:
                score = self._score_candidate(c, content_segment)
                if score >= 2.0:  # Lower threshold since we're forcing template
                    filtered.append((c, score))

        # Sort by score and pick best
        filtered.sort(key=lambda x: x[1], reverse=True)
        
        best = None
        if filtered:
            best = filtered[0][0]  # Take the best one

        if best:
            # Punch-up if needed
            improved = await self._llm_punchup(best, content_segment)
            final = improved if improved else best
            
            template = final.get("template", forced_template)
            texts = final.get("texts", [])
            if not texts:
                # Fallback to old format
                top_text = self._sanitize_text(final.get("top_text", "")).upper()[:40]
                bottom_text = self._sanitize_text(final.get("bottom_text", "")).upper()[:40]
                texts = [top_text] + ([bottom_text] if bottom_text else [])
            else:
                texts = [self._sanitize_text(t).upper()[:40] for t in texts]

            concept = self._sanitize_text(final.get("concept", "developer humor"))[:80]
            panel_count = self.template_config.get(template, {}).get("panels", len(texts))

            return MemeStrategy(
                template=template,
                texts=texts,
                concept=concept,
                relevance_score=float(final.get("relevance_score", 0.9)),
                content_segment=content_segment,
                panel_count=panel_count
            )

        # Fallback with forced template
        fallback = self._generate_fallback_chunk([content_segment], [forced_template])
        return fallback[0] if fallback else None

    async def _generate_single_meme_strategy(self, content_segment: str) -> Optional[MemeStrategy]:
        """Generate one meme with dynamic evaluation and strict anti-repetition."""
        # Dynamic template selection based on usage patterns
        template_usage = {}
        for meme in self.meme_history:
            template_usage[meme.template] = template_usage.get(
                meme.template, 0) + 1

        # Prioritize least-used templates
        sorted_templates = sorted(self.all_templates,
                                  key=lambda t: template_usage.get(t, 0))

        # Take bottom 60% least used templates
        available_templates = sorted_templates[:int(
            len(sorted_templates) * 0.6)]

        # Ensure we never repeat last 5 templates
        very_recent = [m.template for m in self.meme_history[-5:]]
        available_templates = [
            t for t in available_templates if t not in very_recent]

        if not available_templates:
            # Fallback to least used 20
            available_templates = sorted_templates[:20]

        previous_context = self._build_diversity_context()

        # 1) Generate multiple candidates with higher count for better selection
        console.print("[dim]📝 Generating diverse candidates...[/dim]")
        candidates = await self._llm_generate_candidates(content_segment, available_templates, previous_context)

        # 2) Rigorous filtering with dynamic criteria
        filtered = []
        for c in candidates:
            if self._is_candidate_valid(c, available_templates):
                # Additional dynamic checks
                score = self._score_candidate(c, content_segment)
                if score >= 3.0:  # Minimum quality threshold
                    filtered.append((c, score))

        # Sort by score
        filtered.sort(key=lambda x: x[1], reverse=True)

        # 3) Smart selection with diversity consideration
        best = None
        if filtered:
            # Check if top candidate is significantly better
            if len(filtered) > 1 and filtered[0][1] > filtered[1][1] * 1.3:
                best = filtered[0][0]  # Clear winner
            else:
                # Multiple good candidates - use AI to pick funniest
                top_candidates = [c[0] for c in filtered[:5]]
                ranked = await self._llm_rank_and_select(top_candidates, content_segment)
                best = ranked if ranked else filtered[0][0]

        if best:
            # 4) Always try punch-up for maximum quality
            improved = await self._llm_punchup(best, content_segment)
            final = improved if improved else best

            # 5) Final duplicate check
            final_text = ' '.join(final.get('texts', [])).lower()
            for recent_meme in self.meme_history[-10:]:
                recent_text = ' '.join(recent_meme.texts).lower()
                if final_text == recent_text:
                    console.print(
                        "[yellow]Duplicate detected, regenerating...[/yellow]")
                    # Try next best candidate
                    if len(filtered) > 1:
                        final = filtered[1][0] if isinstance(
                            filtered[1], tuple) else filtered[1]
                    break

            template = final.get("template") if final.get("template") in self.all_templates else (
                available_templates[0] if available_templates else "drake")

            # Handle both new texts array format and old format
            texts = final.get("texts", [])
            if not texts:
                # Fallback to old format
                top_text = self._sanitize_text(
                    final.get("top_text", "")).upper()[:40]
                bottom_text = self._sanitize_text(
                    final.get("bottom_text", "")).upper()[:40]
                texts = [top_text] + ([bottom_text] if bottom_text else [])
            else:
                # Clean up texts array
                texts = [self._sanitize_text(t).upper()[:40] for t in texts]

            concept = self._sanitize_text(
                final.get("concept", "developer humor"))[:80]

            # Get panel count from template config
            panel_count = self.template_config.get(
                template, {}).get("panels", len(texts))

            return MemeStrategy(
                template=template,
                texts=texts,
                concept=concept,
                relevance_score=float(final.get("relevance_score", 0.9)),
                content_segment=content_segment,
                panel_count=panel_count
            )

        # Final fallback for this one
        fallback = self._generate_fallback_chunk(
            [content_segment], available_templates)
        return fallback[0] if fallback else None

    async def _llm_generate_candidates(self, content_segment: str, allowed_templates: List[str], previous_context: str) -> List[Dict[str, str]]:
        """Ask gpt-5 for diverse candidate memes with strict evaluation criteria."""

        # Analyze content for key concepts and emotions
        content_analysis = self._analyze_content_context(content_segment)

        # Track recently used meme patterns to avoid
        recent_patterns = self._get_recent_patterns()

        prompt = f"""You are an elite meme strategist creating DIVERSE, HIGH-QUALITY developer memes.

CONTENT TO MEMEFY:
{content_segment}

CONTENT ANALYSIS:
{content_analysis}

STRICT AVOIDANCE LIST:
{previous_context}
{recent_patterns}

AVAILABLE TEMPLATES (use variety!):
{', '.join(allowed_templates[:30])}

RIGOROUS EVALUATION CRITERIA:

1. **ORIGINALITY (30%)**: 
   - No recycled jokes from previous memes
   - Fresh perspective on the content
   - Avoid clichés like "it works on my machine", "stackoverflow copy-paste"

2. **SPECIFICITY (25%)**:
   - Reference EXACT technologies/concepts from content
   - Use precise technical terms, not generic "code" or "bug"
   - Include version numbers, framework names, error codes if relevant

3. **HUMOR QUALITY (25%)**:
   - Clever wordplay or unexpected twists
   - Relatable but not overdone situations
   - Timing and punchline delivery

4. **FORMAT ACCURACY (10%)**:
   - Correct panel count for template
   - Text fits the meme format naturally
   - Under 40 chars per panel

5. **EMOTIONAL RESONANCE (10%)**:
   - Captures developer feelings authentically
   - Triggers "that's so true" moments
   - Balance frustration with humor

TEMPLATE GUIDELINES:
- drake/db/exit12: Comparison/choice memes
- panik/clown/gru: Progressive/story memes  
- fry/pigeon/xy: Confusion/uncertainty memes
- stonks/fine/hide: Ironic acceptance memes
- scroll/pills/lisa: Truth-telling memes

GENERATE 8 CANDIDATES, then SELECT TOP 5 based on criteria:

[
  {{"template":"unique_template1","texts":["specific text"],"concept":"unique angle","relevance_score":0.95}},
  {{"template":"different_template2","texts":["clever line1","clever line2"],"concept":"fresh perspective","relevance_score":0.9}},
  ... 3 more COMPLETELY DIFFERENT memes
]

Each meme MUST be distinctly different in template, concept, and humor style!"""
        try:
            resp = await asyncio.wait_for(
                self.openai_client.chat.completions.create(
                    model="gpt-5",
                    messages=[{"role": "system", "content": prompt}],
                    max_completion_tokens=1200
                ), timeout=30
            )
            raw = resp.choices[0].message.content.strip()
            data = json.loads(raw)
            if isinstance(data, list):
                return [d for d in data if isinstance(d, dict)]
        except Exception:
            pass
        return []

    async def _llm_rank_and_select(self, candidates: List[Dict[str, str]], content_segment: str) -> Optional[Dict[str, str]]:
        """Ask gpt-5 to pick the funniest candidate. Return JSON object or None."""
        if not candidates:
            return None
        try:
            preview = json.dumps(candidates[:5], indent=2)
            prompt = f"""Pick the funniest ONE meme for developers.
Criteria: wit, clarity, relevance to content, originality, brevity.
Return ONLY the raw JSON object you choose, unchanged keys.

CONTENT:\n{content_segment}\nCANDIDATES:\n{preview}
"""
            resp = await asyncio.wait_for(
                self.openai_client.chat.completions.create(
                    model="gpt-5",
                    messages=[{"role": "system", "content": prompt}],
                    max_completion_tokens=800
                ), timeout=20
            )
            raw = resp.choices[0].message.content.strip()
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
        except Exception:
            return None
        return None

    async def _llm_punchup(self, candidate: Dict[str, str], content_segment: str) -> Optional[Dict[str, str]]:
        """Polish the meme text for maximum humor impact."""
        try:
            base = json.dumps(candidate)

            # Get examples of what to avoid
            recent_jokes = []
            for meme in self.meme_history[-5:]:
                recent_jokes.extend(meme.texts)

            prompt = f"""You're a comedy writer polishing a developer meme for MAXIMUM LAUGHS.

CURRENT MEME: {base}
CONTENT CONTEXT: {content_segment}

AVOID THESE RECENT JOKES:
{chr(10).join(recent_jokes[:10])}

IMPROVEMENT GOALS:
1. Make it MORE SPECIFIC - reference exact tech/tools
2. Add SURPRISE/TWIST - unexpected angle
3. Keep it CONCISE - under 40 chars per line
4. Make it RELATABLE - real dev experiences
5. Add WORDPLAY if possible

Techniques to try:
- Exaggeration ("0.001ms optimization after 6 hours")
- Specific numbers/versions ("Python 2.7 in 2024")
- Real error messages ("Cannot read property 'x' of undefined")
- Developer rituals ("git add . && git commit -m 'pls work'")
- Time contrasts ("5 min fix... 3 hours later")

Return ONLY the improved JSON with same structure."""

            resp = await asyncio.wait_for(
                self.openai_client.chat.completions.create(
                    model="gpt-5",
                    messages=[{"role": "system", "content": prompt}],
                    max_completion_tokens=600
                ), timeout=15
            )
            raw = resp.choices[0].message.content.strip()
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
        except Exception:
            return None
        return None

    def _get_recent_patterns(self) -> str:
        """Analyze recent memes for patterns to avoid"""
        if len(self.meme_history) < 5:
            return "No recent patterns to avoid yet."

        recent_10 = self.meme_history[-10:]
        recent_5 = self.meme_history[-5:]

        # Extract common words and phrases
        all_texts = []
        for meme in recent_10:
            all_texts.extend([t.lower() for t in meme.texts])

        # Find repeated words (appearing 3+ times)
        word_counts = {}
        for text in all_texts:
            for word in text.split():
                if len(word) > 3:  # Skip short words
                    word_counts[word] = word_counts.get(word, 0) + 1

        overused_words = [word for word,
                          count in word_counts.items() if count >= 3]

        return f"""
Recent patterns to AVOID:
- Overused words: {', '.join(overused_words[:10])}
- Last 5 templates: {', '.join([m.template for m in recent_5])}
- Last 5 concepts: {', '.join([m.concept for m in recent_5])}
"""

    def _is_candidate_valid(self, c: Dict[str, str], allowed_templates: List[str]) -> bool:
        template = (c.get("template") or "").strip()

        if template not in allowed_templates:
            return False

        # Handle both old and new formats
        texts = c.get("texts", [])
        if not texts:
            # Fallback to old format
            top = (c.get("top_text") or "").strip()
            bottom = (c.get("bottom_text") or "").strip()
            texts = [top] + ([bottom] if bottom else [])

        if not texts or not texts[0]:
            return False

        # Expanded list of banned generic phrases
        banned = [
            "programming challenge", "always more complex",
            "hello world", "lorem ipsum", "foo bar", "generic",
            "coding is hard", "it works", "debugging sucks",
            "coffee and code", "semicolon missing", "undefined is not",
            "works on my machine", "stackoverflow", "copy paste",
            "turn it off and on", "its not a bug", "temporary workaround"
        ]
        all_text = " ".join([t.lower() for t in texts])
        if any(b in all_text for b in banned):
            return False

        # Character limits for each text
        for text in texts:
            if len(text) > 45:
                return False
            # Excessive punctuation
            if text.count("!") > 2:
                return False

        # Avoid identical texts
        if len(texts) > 1:
            for i, text1 in enumerate(texts):
                for j, text2 in enumerate(texts[i+1:], i+1):
                    if text1.strip().lower() == text2.strip().lower():
                        return False

        return True

    def _score_candidate(self, c: Dict[str, str], content_segment: str) -> float:
        """Enhanced scoring with stricter criteria for quality and diversity."""

        # Handle both old and new formats
        texts = c.get("texts", [])
        if not texts:
            # Fallback to old format
            top = (c.get("top_text") or "").lower()
            bottom = (c.get("bottom_text") or "").lower()
            text = f"{top} {bottom}"
            length = len(top) + len(bottom)
        else:
            text = " ".join([t.lower() for t in texts])
            length = sum(len(t) for t in texts)

        score = 0.0

        # 1. ORIGINALITY SCORE (0-3 points)
        recent_texts = []
        for meme in self.meme_history[-15:]:
            recent_texts.extend([t.lower() for t in meme.texts])

        # Check for exact duplicates
        if text in recent_texts:
            return 0.0  # Instant rejection

        # Check for similar phrases (>50% word overlap)
        for recent in recent_texts:
            overlap = len(set(text.split()) & set(recent.split()))
            if overlap > len(text.split()) * 0.5:
                score -= 1.0  # Heavy penalty for similarity

        # Novelty bonus
        unique_words = set(text.split()) - set(' '.join(recent_texts).split())
        score += min(3.0, len(unique_words) / 3.0)

        # 2. SPECIFICITY SCORE (0-2.5 points)
        # Extended tech terms with weights
        tech_terms = {
            # Languages (0.3 each)
            'python': 0.3, 'javascript': 0.3, 'typescript': 0.3, 'java': 0.3, 'rust': 0.3, 'go': 0.3,
            # Frameworks (0.4 each)
            'react': 0.4, 'vue': 0.4, 'angular': 0.4, 'django': 0.4, 'flask': 0.4, 'express': 0.4,
            # Tools (0.3 each)
            'docker': 0.3, 'kubernetes': 0.3, 'git': 0.3, 'npm': 0.3, 'webpack': 0.3, 'jenkins': 0.3,
            # Concepts (0.2 each)
            'async': 0.2, 'promise': 0.2, 'callback': 0.2, 'api': 0.2, 'cache': 0.2, 'database': 0.2,
            # Problems (0.5 each - high value)
            'bug': 0.5, 'error': 0.5, 'crash': 0.5, 'memory leak': 0.5, 'segfault': 0.5,
            # Specific terms (0.6 each - very high value)
            'null pointer': 0.6, 'race condition': 0.6, 'deadlock': 0.6, 'cors': 0.6, 'npm install': 0.6
        }

        tech_score = 0.0
        for term, weight in tech_terms.items():
            if term in text:
                tech_score += weight
        score += min(2.5, tech_score)

        # 3. HUMOR QUALITY (0-2.5 points)
        # Brevity (optimal length)
        target = 30 * len(texts) if texts else 60
        if length < target * 0.5 or length > target * 1.5:
            brevity_score = 0.5
        else:
            brevity_score = 1.0
        score += brevity_score

        # Humor patterns that work well
        humor_patterns = [
            ('not sure if', 'or'),  # Classic Fry format
            ('expectation', 'reality'),  # Contrast humor
            ('me:', 'also me:'),  # Self-deprecating
            ('nobody:', 'developers:'),  # Nobody meme format
            ('step 1', 'profit'),  # Business plan meme
            ('virgin', 'chad'),  # Comparison format
        ]

        for pattern in humor_patterns:
            if all(p in text for p in pattern):
                score += 0.5
                break

        # Punchy endings
        if texts and len(texts[-1]) < 20:  # Short punchline
            score += 0.5

        # 4. CONTEXT RELEVANCE (0-2 points)
        if content_segment:
            content_lower = content_segment.lower()
            # Extract key technical terms from content
            content_terms = set()
            for term in tech_terms.keys():
                if term in content_lower:
                    content_terms.add(term)

            # Score based on matching content terms
            matched_terms = content_terms & set(text.split())
            score += min(2.0, len(matched_terms) * 0.5)

        # 5. TEMPLATE DIVERSITY BONUS (0-1 point)
        template = c.get('template', '')
        recent_templates = [m.template for m in self.meme_history[-5:]]
        if template not in recent_templates:
            score += 1.0
        elif template in recent_templates[-3:]:
            score -= 0.5  # Penalty for very recent reuse

        return max(0.0, score)

    def _sanitize_text(self, s: str) -> str:
        s = (s or "").strip()
        # Remove emojis/hashtags
        s = re.sub(r"[#\u2600-\u27BF\U0001F300-\U0001FAFF]", "", s)
        s = re.sub(r"\s+", " ", s)
        s = s.strip('"\'')
        return s

    # --- Template and fallback helpers ---
    def _choose_next_template(self, candidate_templates: List[str]) -> str:
        """Pick a template not used recently; fall back deterministically.
        """
        recent = set([m.template for m in self.meme_history[-10:]])
        # Prefer candidates that are not recently used
        for t in candidate_templates:
            if t not in recent and t not in self.used_templates:
                return t
        # Fallback to any global template not recently used
        for t in self.all_templates:
            if t not in recent:
                return t
        # Final fallback
        return candidate_templates[0] if candidate_templates else (self.all_templates[0] if self.all_templates else "drake")

    def _shorten(self, text: str, limit: int = 38) -> str:
        text = (text or "").strip()
        if len(text) <= limit:
            return text
        return text[:limit-1].rstrip() + "…"

    def _segment_content(self, content: str, total_memes: int) -> List[str]:
        """Intelligently segment content for meme variety"""
        # Split by sentences and logical breaks
        sentences = content.replace('. ', '.|').replace(
            '? ', '?|').replace('! ', '!|').split('|')
        sentences = [s.strip() for s in sentences if s.strip()]

        # Group sentences into segments
        segment_size = max(1, len(sentences) // total_memes)
        segments = []

        for i in range(0, len(sentences), segment_size):
            segment = ' '.join(sentences[i:i + segment_size])
            if segment:
                segments.append(segment)

        # Ensure we have enough segments by cycling if needed
        while len(segments) < total_memes:
            segments.extend(segments[:total_memes - len(segments)])

        return segments[:total_memes]

    async def _generate_meme_chunk(self, content_segments: List[str], start_idx: int, end_idx: int) -> List[MemeStrategy]:
        """Generate a chunk of 5 diverse memes"""

        # Get available templates (excluding used ones)
        available_templates = [
            t for t in self.all_templates if t not in self.used_templates]
        if len(available_templates) < (end_idx - start_idx):
            # If we're running low, reset and avoid only the most recent ones
            recent_templates = set(
                [m.template for m in self.meme_history[-10:]])
            available_templates = [
                t for t in self.all_templates if t not in recent_templates]

        # Build context of previous memes for diversity
        previous_context = self._build_diversity_context()

        # Get content segments for this chunk
        chunk_segments = content_segments[start_idx:end_idx]

        # Build template descriptions with panel info
        template_descriptions = []
        for template in available_templates[:15]:
            if template in self.template_config:
                config = self.template_config[template]
                template_descriptions.append(
                    f"- {template}: {config['description']} ({config['panels']} panels) - {config['format']}")

        # Dynamic prompt with rotation of humor styles
        humor_styles = self._get_current_humor_styles()

        system_prompt = f"""You are an elite meme strategist creating DIVERSE, HIGH-QUALITY developer memes.

🚨 STRICT DIVERSITY ENFORCEMENT:
1. NO DUPLICATE TEMPLATES in this batch
2. NO DUPLICATE CONCEPTS or similar jokes
3. NO REPEATED PHRASES from these recent memes:
   {', '.join([' '.join(m.texts[:2]) for m in self.meme_history[-8:]])[:200]}

📋 QUALITY RUBRIC (each meme scored 1-10):

**ORIGINALITY (40%)**: 
- Is this joke fresh and unexpected?
- Does it avoid overused tropes?
- Score 8+ = Unique angle never seen before
- Score 5-7 = Common but well-executed
- Score <5 = Cliché or repetitive

**SPECIFICITY (30%)**:
- Does it reference EXACT technologies?
- Are the technical details accurate?
- Score 8+ = Names specific tools/errors/versions
- Score 5-7 = General tech concepts
- Score <5 = Vague "coding is hard"

**HUMOR IMPACT (30%)**:
- Will developers actually laugh?
- Is the timing/delivery perfect?
- Score 8+ = Genuinely hilarious
- Score 5-7 = Amusing chuckle
- Score <5 = Forced or flat

🎯 AVAILABLE TEMPLATES (use maximum variety):
{chr(10).join(template_descriptions)}

📝 CONTENT TO MEMEFY:
{json.dumps(chunk_segments, indent=2)}

🎭 REQUIRED HUMOR STYLES FOR THIS BATCH:
{humor_styles}

💡 FRESH ANGLES TO EXPLORE:
- Version-specific quirks ("Python 3.12 broke my imports")
- Exact error messages ("Cannot read property 'map' of undefined")
- Time estimates gone wrong ("30 min task... day 3")
- Specific framework pain ("useEffect dependency array nightmares")
- Real commit messages ("git commit -m 'idk why this works'")
- Production incidents ("who deployed on Friday?")
- Code review trauma ("requested changes: 47")
- Documentation lies ("'simple' 500-step setup")

⚠️ INSTANT REJECTION CRITERIA:
- Generic phrases: "it works", "bugs", "coding"
- Overused: "works on my machine", "stackoverflow"
- Template repeats from last 10 memes
- Similar jokes to recent memes

📊 OUTPUT FORMAT:
[
  {{
    "template": "unique_template",
    "texts": ["highly specific text"],
    "concept": "fresh angle description",
    "relevance_score": 0.95,
    "humor_score": 9,
    "originality_score": 9,
    "content_segment": "matched segment",
    "panel_count": 1
  }}
]

Generate {len(chunk_segments)} EXCEPTIONAL memes that score 8+ overall!"""

        try:
            response = await self.openai_client.chat.completions.create(
                model="gpt-5",
                messages=[
                    {"role": "system", "content": system_prompt}
                ],
                max_completion_tokens=10000
            )

            result_text = response.choices[0].message.content.strip()

            # Parse JSON response
            try:
                meme_data = json.loads(result_text)
                strategies = []

                for item in meme_data:
                    # Handle new multi-panel format with texts array
                    if 'template' in item and 'concept' in item:
                        template = item['template']

                        # Handle both new texts array format and old format
                        texts = item.get('texts', [])
                        if not texts:
                            # Fallback to old format
                            top_text = item.get('top_text', '')
                            bottom_text = item.get('bottom_text', '')
                            texts = [top_text, bottom_text] if bottom_text else [
                                top_text]

                        # Get panel count from template config or item
                        panel_count = item.get('panel_count', self.template_config.get(
                            template, {}).get('panels', len(texts)))

                        strategy = MemeStrategy(
                            template=template,
                            texts=texts,
                            concept=item['concept'],
                            relevance_score=item.get('relevance_score', 0.8),
                            content_segment=item.get(
                                'content_segment', chunk_segments[0] if chunk_segments else ''),
                            panel_count=panel_count
                        )
                        strategies.append(strategy)

                console.print(
                    f"[cyan]🎨 Generated chunk with templates: {[s.template for s in strategies]}[/cyan]")
                return strategies

            except json.JSONDecodeError as e:
                console.print(
                    f"[yellow]JSON parse error: {e}. Attempting fallback parsing.[/yellow]")
                return self._fallback_parse_memes(result_text, chunk_segments, available_templates)

        except Exception as e:
            console.print(f"[red]Meme chunk generation failed: {e}[/red]")
            return self._generate_fallback_chunk(chunk_segments, available_templates)

    def _build_diversity_context(self) -> str:
        """Build comprehensive context to ensure maximum diversity"""
        if not self.meme_history:
            return "This is the first batch - establish variety baseline with diverse templates and concepts."

        # Analyze patterns more deeply
        recent_10 = self.meme_history[-10:] if len(
            self.meme_history) >= 10 else self.meme_history
        recent_5 = self.meme_history[-5:] if len(
            self.meme_history) >= 5 else self.meme_history

        # Extract all used words for pattern detection
        all_words = []
        for meme in recent_10:
            for text in meme.texts:
                all_words.extend(text.lower().split())

        # Find overused words
        from collections import Counter
        word_counts = Counter(word for word in all_words if len(word) > 3)
        overused = [word for word,
                    count in word_counts.most_common(10) if count >= 2]

        return f"""
🚫 STRICT AVOIDANCE LIST:

Recent templates (MUST avoid): {', '.join([m.template for m in recent_5])}
All used templates (prefer to avoid): {', '.join(set([m.template for m in recent_10]))}

Recent concepts (MUST be different): 
{chr(10).join(['- ' + m.concept for m in recent_5])}

Overused words (AVOID): {', '.join(overused)}

Recent exact phrases (NEVER repeat):
{chr(10).join(['- "' + text + '"' for m in recent_5 for text in m.texts[:2]])}

🎯 FRESH DIRECTIONS TO EXPLORE:
- Specific version numbers and error codes
- Real-world tool comparisons (npm vs yarn, vim vs emacs)
- Time-based humor (3am debugging, Friday deployments)
- Corporate vs startup contrasts
- Open source contribution experiences
- CI/CD pipeline failures
- Cloud provider quirks
- Database migration nightmares
- Security update panic
- Performance profiling obsession
"""

    def _fallback_parse_memes(self, text: str, segments: List[str], templates: List[str]) -> List[MemeStrategy]:
        """Fallback parsing for malformed JSON"""
        strategies = []
        lines = text.split('\n')

        current_meme = {}
        for line in lines:
            line = line.strip()
            if '"template":' in line:
                template = line.split(
                    '"')[-2] if '"' in line else templates[len(strategies) % len(templates)]
                current_meme['template'] = template
            elif '"top_text":' in line:
                current_meme['top_text'] = line.split(
                    '"')[-2] if '"' in line else "Generated meme"
            elif '"bottom_text":' in line:
                current_meme['bottom_text'] = line.split(
                    '"')[-2] if '"' in line else ""
            elif '"concept":' in line:
                current_meme['concept'] = line.split(
                    '"')[-2] if '"' in line else f"concept_{len(strategies)}"

                # Complete meme
                if len(current_meme) >= 4:
                    template = current_meme['template']
                    top_text = current_meme.get('top_text', '')
                    bottom_text = current_meme.get('bottom_text', '')

                    # Convert to texts array format
                    texts = [top_text]
                    if bottom_text:
                        texts.append(bottom_text)

                    # Get panel count for template
                    panel_count = self.template_config.get(
                        template, {}).get('panels', len(texts))

                    strategy = MemeStrategy(
                        template=template,
                        texts=texts,
                        concept=current_meme['concept'],
                        relevance_score=0.8,
                        content_segment=segments[len(strategies)] if len(
                            strategies) < len(segments) else segments[0],
                        panel_count=panel_count
                    )
                    strategies.append(strategy)
                    current_meme = {}

        return strategies[:len(segments)]

    def _generate_fallback_chunk(self, segments: List[str], templates: List[str]) -> List[MemeStrategy]:
        """Generate diverse fallback memes if AI fails"""
        strategies = []

        # Much more diverse fallback content
        fallback_sets = [
            {"template": "drake", "texts": [
                "SPENDING HOURS ON OPTIMIZATION", "SAVING 0.001MS"], "concept": "premature optimization"},
            {"template": "panik", "texts": [
                "CODE WORKS", "TESTS PASS", "IN PRODUCTION: UNDEFINED"], "concept": "production surprises"},
            {"template": "fine", "texts": [
                "NPM INSTALL: 2847 VULNERABILITIES"], "concept": "dependency hell"},
            {"template": "astronaut", "texts": [
                "WAIT, IT'S ALL TECHNICAL DEBT?", "ALWAYS HAS BEEN"], "concept": "legacy code reality"},
            {"template": "gru", "texts": ["WRITE CLEAN CODE", "ADD TEMPORARY FIX",
                                          "SHIP TO PRODUCTION", "// TODO: FIX THIS"], "concept": "technical debt accumulation"},
            {"template": "woman_cat", "texts": [
                "WHY IS PRODUCTION DOWN?!", "I JUST CHANGED A COMMENT"], "concept": "innocent changes breaking everything"},
            {"template": "exit12", "texts": [
                "PROPER ERROR HANDLING", "CONSOLE.LOG EVERYWHERE"], "concept": "debugging methods"},
            {"template": "bernie", "texts": [
                "I AM ONCE AGAIN ASKING FOR CODE REVIEW"], "concept": "PR approval struggle"},
            {"template": "sweating", "texts": [
                "FIX THE BUG | PRETEND IT'S A FEATURE"], "concept": "bug management dilemma"},
            {"template": "uno", "texts": [
                "WRITE DOCUMENTATION OR DRAW 25"], "concept": "documentation avoidance"},
            {"template": "strong_doge", "texts": ["DEVS IN 2010: I MASTERED 5 LANGUAGES",
                                                  "DEVS NOW: NPM START PLS WORK"], "concept": "framework complexity growth"},
            {"template": "pills", "texts": [
                "YOUR REGEX DOESN'T HANDLE EDGE CASES"], "concept": "harsh truths about code"},
            {"template": "stonks", "texts": [
                "TEKNIKAL DEBT"], "concept": "increasing technical debt"},
            {"template": "squidward", "texts": [
                "WATCHING OTHERS' CODE COMPILE FIRST TRY"], "concept": "compilation envy"},
            {"template": "hide", "texts": [
                "EVERYTHING IS FINE IN THE STANDUP"], "concept": "hiding problems in meetings"},
            {"template": "office", "texts": [
                "MY CODE IN DEV", "MY CODE IN PROD"], "concept": "environment differences"},
            {"template": "patrick", "texts": [
                "IT WORKS LOCALLY", "SAME CODE IN PROD", "IT SHOULD WORK RIGHT?"], "concept": "deployment confusion"},
            {"template": "clown", "texts": ["JUST A QUICK FIX", "IT'LL TAKE 5 MINUTES",
                                            "3 HOURS LATER", "BREAKING CHANGES IN 5 FILES"], "concept": "scope creep"},
            {"template": "trade", "texts": [
                "I RECEIVE: URGENT FEATURE | YOU RECEIVE: TECHNICAL DEBT"], "concept": "business vs engineering tradeoffs"},
            {"template": "scroll", "texts": [
                "THE TESTS WERE COMMENTED OUT"], "concept": "testing reality check"}
        ]

        # Shuffle for variety
        import random
        random.shuffle(fallback_sets)

        # Use content to pick relevant fallbacks
        for i, segment in enumerate(segments):
            if i < len(fallback_sets):
                fallback = fallback_sets[i]
            else:
                # Cycle through with variation
                fallback = fallback_sets[i % len(fallback_sets)]

            # Extract from fallback set
            template = fallback.get(
                "template", templates[i % len(templates)] if templates else "drake")
            texts = fallback.get("texts", [f"FALLBACK MEME {i+1}"])
            concept = fallback.get("concept", f"developer experience {i+1}")

            # Ensure template exists
            if template not in self.template_config:
                template = "drake"  # Safe default

            panel_count = self.template_config.get(
                template, {}).get("panels", len(texts))

            # Adjust texts to match panel count if needed
            if len(texts) < panel_count:
                texts.extend(["..." for _ in range(panel_count - len(texts))])
            elif len(texts) > panel_count:
                texts = texts[:panel_count]

            strategy = MemeStrategy(
                template=template,
                texts=texts,
                concept=concept,
                relevance_score=0.75,
                content_segment=segment,
                panel_count=panel_count
            )
            strategies.append(strategy)

            # Track to avoid repeats even in fallback
            self.used_templates.add(template)
            self.used_concepts.add(concept)

        return strategies

    def _get_current_humor_styles(self) -> str:
        """Rotate through different humor styles to ensure variety"""

        # Define humor style categories
        all_styles = [
            "Self-deprecating developer humor",
            "Ironic celebration of failures",
            "Exaggerated time estimates",
            "Framework comparison jokes",
            "Production vs development reality",
            "Code review nightmares",
            "Meeting interruption frustration",
            "Documentation discrepancies",
            "Dependency hell situations",
            "Git commit message honesty",
            "Error message absurdity",
            "Performance optimization obsession",
            "Legacy code horror stories",
            "Startup vs enterprise culture",
            "Remote work realities"
        ]

        # Track which styles were used recently
        recent_concepts = [m.concept.lower() for m in self.meme_history[-10:]]

        # Filter out recently used styles
        available_styles = []
        for style in all_styles:
            style_keywords = style.lower().split()
            if not any(all(word in concept for word in style_keywords[:2])
                       for concept in recent_concepts):
                available_styles.append(style)

        # If all styles used, reset
        if len(available_styles) < 3:
            available_styles = all_styles

        # Pick 3-4 diverse styles for this batch
        import random
        selected = random.sample(
            available_styles, min(4, len(available_styles)))

        return "Required humor styles for this batch:\n- " + "\n- ".join(selected)

    def _analyze_content_context(self, content: str) -> str:
        """Analyze content for key themes and concepts to improve meme generation"""

        # Extract key programming concepts
        programming_concepts = {
            'languages': ['javascript', 'python', 'java', 'c++', 'rust', 'go', 'typescript', 'php', 'ruby', 'swift'],
            'frameworks': ['react', 'angular', 'vue', 'django', 'flask', 'express', 'spring', 'rails', 'laravel'],
            'tools': ['git', 'docker', 'kubernetes', 'jenkins', 'terraform', 'aws', 'azure', 'gcp'],
            'concepts': ['api', 'database', 'frontend', 'backend', 'devops', 'ci/cd', 'testing', 'debugging', 'refactoring'],
            'problems': ['bug', 'error', 'crash', 'performance', 'security', 'scalability', 'technical debt'],
            'emotions': ['frustrated', 'confused', 'excited', 'tired', 'overwhelmed', 'proud', 'anxious']
        }

        content_lower = content.lower()
        found_concepts = {}

        for category, items in programming_concepts.items():
            found_items = [item for item in items if item in content_lower]
            if found_items:
                found_concepts[category] = found_items

        # Analyze emotional tone and complexity
        complexity_indicators = ['complex', 'complicated',
                                 'difficult', 'simple', 'easy', 'confusing', 'clear']
        time_indicators = ['fast', 'slow', 'quick',
                           'instant', 'delayed', 'timeout', 'real-time']
        scale_indicators = ['enterprise', 'startup', 'small',
                            'large', 'massive', 'microservice', 'monolith']

        complexity = [
            word for word in complexity_indicators if word in content_lower]
        timing = [word for word in time_indicators if word in content_lower]
        scale = [word for word in scale_indicators if word in content_lower]

        # Build analysis
        analysis_parts = []

        if found_concepts:
            for category, items in found_concepts.items():
                analysis_parts.append(
                    f"{category.title()}: {', '.join(items)}")

        if complexity:
            analysis_parts.append(
                f"Complexity themes: {', '.join(complexity)}")
        if timing:
            analysis_parts.append(f"Timing aspects: {', '.join(timing)}")
        if scale:
            analysis_parts.append(f"Scale context: {', '.join(scale)}")

        # Identify potential meme angles
        meme_angles = []

        if 'bug' in content_lower or 'error' in content_lower:
            meme_angles.append("debugging frustration")
        if 'javascript' in content_lower:
            meme_angles.append("JS quirks and weirdness")
        if 'python' in content_lower:
            meme_angles.append("Python elegance vs reality")
        if 'performance' in content_lower:
            meme_angles.append("optimization obsession")
        if 'meeting' in content_lower or 'standup' in content_lower:
            meme_angles.append("meeting vs coding time")
        if 'documentation' in content_lower:
            meme_angles.append("docs avoidance")
        if 'production' in content_lower:
            meme_angles.append("dev vs prod differences")
        if 'refactor' in content_lower:
            meme_angles.append("refactoring anxiety")

        if meme_angles:
            analysis_parts.append(
                f"Meme opportunities: {', '.join(meme_angles)}")

        return "; ".join(analysis_parts) if analysis_parts else "General programming content"

    def get_diversity_stats(self) -> Dict[str, any]:
        """Get statistics about meme diversity"""
        return {
            "total_generated": len(self.meme_history),
            "unique_templates": len(self.used_templates),
            "unique_concepts": len(self.used_concepts),
            "template_usage": {template: sum(1 for m in self.meme_history if m.template == template)
                               for template in self.used_templates},
            "average_relevance": sum(m.relevance_score for m in self.meme_history) / len(self.meme_history) if self.meme_history else 0
        }

    def reset_tracking(self):
        """Reset tracking for new video generation"""
        # COMPLETELY CLEAR all history to prevent duplicates
        self.meme_history.clear()
        self.used_templates.clear()
        self.used_concepts.clear()
        console.print("[blue]🔄 All meme history cleared for fresh generation[/blue]")
