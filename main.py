#!/usr/bin/env python3

import os
import re
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from sudachipy import dictionary, tokenizer

    SUDACHIPY_AVAILABLE = True
except ImportError:
    SUDACHIPY_AVAILABLE = False
    print("Warning: SudachiPy not available. Install with: pip install sudachipy")

try:
    import MeCab

    MECAB_AVAILABLE = True
except ImportError:
    MECAB_AVAILABLE = False
    print("Warning: MeCab not available. Install with: pip install mecab-python3")

try:
    from pyknp import KNP, Juman

    JUMAN_KNP_AVAILABLE = True
except ImportError:
    JUMAN_KNP_AVAILABLE = False


class BaseDocumentAnalyzer(ABC):
    """Base class for document analyzers that find unknown/technical terms."""

    def __init__(self, name: str):
        self.name = name

    def load_document(self, input_path: str) -> str:
        """Load document from file (txt, md, or plain text)."""
        path = Path(input_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {input_path}")

        with open(path, "r", encoding="utf-8") as f:
            content = f.read()

        return self.preprocess_text(content)

    def preprocess_text(self, text: str) -> str:
        """Clean and preprocess text for analysis."""
        text = re.sub(r"#{1,6}\s+", "", text)
        text = re.sub(r"\*{1,2}(.*?)\*{1,2}", r"\1", text)
        text = re.sub(r"`{1,3}(.*?)`{1,3}", r"\1", text)
        text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)

        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = text.strip()

        return text

    @abstractmethod
    def analyze_text(self, text: str) -> Dict[str, Any]:
        """Analyze text and return structured results."""
        pass

    @abstractmethod
    def get_unknown_words(self, text: str) -> List[str]:
        """Extract unknown/technical words from text."""
        pass

    def analyze_document(
        self, input_source: str, is_file: bool = True
    ) -> Dict[str, Any]:
        """
        Analyze document from file or direct text.

        Args:
            input_source: File path or text content
            is_file: True if input_source is a file path, False if it's text
        """
        if is_file:
            text = self.load_document(input_source)
        else:
            text = self.preprocess_text(input_source)

        return self.analyze_text(text)

    def save_results(self, results: Dict[str, Any], output_path: str):
        """Save analysis results to file."""
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(f"=== {self.name} Analysis Results ===\n\n")

            f.write(f"Total tokens: {results.get('total_tokens', 0)}\n")
            f.write(f"Unique words: {results.get('unique_words', 0)}\n")
            f.write(f"Unknown words found: {len(results.get('unknown_words', []))}\n\n")

            f.write("=== UNKNOWN/TECHNICAL WORDS ===\n")
            for word_info in results.get("unknown_words", []):
                if isinstance(word_info, dict):
                    f.write(f"Word: {word_info.get('word', '')}\n")
                    f.write(f"  Frequency: {word_info.get('frequency', 0)}\n")
                    f.write(f"  Context: {word_info.get('context', 'N/A')}\n")
                else:
                    f.write(f"Word: {word_info}\n")
                f.write("-" * 30 + "\n")


class SudachiDocumentAnalyzer(BaseDocumentAnalyzer):
    """SudachiPy-based document analyzer."""

    def __init__(self, dict_type="full"):
        super().__init__("SudachiPy")

        if not SUDACHIPY_AVAILABLE:
            raise ImportError("SudachiPy not available")

        try:
            self.tokenizer_obj = dictionary.Dictionary(dict=dict_type).create()
        except TypeError:
            self.tokenizer_obj = dictionary.Dictionary(dict_type=dict_type).create()
        self.mode = tokenizer.Tokenizer.SplitMode.C
        self.MAX_CHUNK_SIZE = 40000
        self.MAX_CHUNK_SIZE_BYTES = 45000

    def _is_unknown_word(
        self, token, surface: str, reading: str, dictionary_form: str, pos: List[str]
    ) -> bool:
        """Determine if a word is unknown/technical using SudachiPy-specific heuristics."""
        if pos and (pos[0] in ["補助記号", "記号"] or len(surface) <= 1):
            return False

        common_katakana = {
            "システム",
            "データ",
            "シート",
            "コンピュータ",
            "プログラム",
            "ソフト",
            "ハード",
            "サービス",
            "ユーザー",
            "クライアント",
            "サーバー",
            "ネットワーク",
            "インターネット",
            "ウェブ",
            "サイト",
            "ページ",
            "ファイル",
            "フォルダ",
            "メール",
            "メッセージ",
            "アプリ",
            "ソリューション",
            "テクノロジー",
            "デジタル",
            "オンライン",
        }
        if surface in common_katakana:
            return False

        if re.search(r"^[a-zA-Z][a-zA-Z0-9_\-\.]*$", surface):
            if len(surface) <= 2 and surface.lower() not in [
                "ai",
                "it",
                "os",
                "db",
                "ui",
                "ux",
            ]:
                return False
            return True

        if re.search(r"^[A-Z]{3,}$", surface):
            return True

        if re.search(r"^[0-9]+(\.[0-9]+)?[a-zA-Z]+$", surface):
            return True

        if (
            re.search(r"[a-zA-Z]", surface)
            and re.search(r"[ひらがなカタカナ漢字]", surface)
            and len(surface) > 2
        ):
            return True

        if re.search(r"[a-zA-Z]+[0-9]+|[0-9]+[a-zA-Z]+", surface):
            return True

        if (
            reading == surface
            and re.search(r"[ア-ン]", surface)
            and len(surface) > 3
            and surface not in common_katakana
        ):
            return True

        return False

    def _chunk_text(self, text: str, max_chunk_size_bytes: int) -> List[str]:
        """Split text into chunks based on byte size, attempting to respect sentence boundaries."""
        text_bytes = text.encode("utf-8")

        if len(text_bytes) <= max_chunk_size_bytes:
            return [text]

        chunks = []
        start_byte = 0
        text_len_bytes = len(text_bytes)

        while start_byte < text_len_bytes:
            tentative_end_byte = min(start_byte + max_chunk_size_bytes, text_len_bytes)

            best_split_byte = tentative_end_byte
            for i in range(tentative_end_byte - 1, start_byte, -1):
                try:
                    window_start = max(i - 3, start_byte)
                    window_end = min(i + 3, text_len_bytes)
                    window_bytes = text_bytes[window_start:window_end]
                    window_str = window_bytes.decode("utf-8")

                    rel_i = i - window_start
                    if rel_i < len(window_bytes):
                        temp_end = i + 1
                        while temp_end <= window_end:
                            try:
                                temp_bytes = text_bytes[i:temp_end]
                                char = temp_bytes.decode("utf-8")
                                if char in ".!?。！？\n":
                                    best_split_byte = temp_end
                                    break
                                else:
                                    break
                            except UnicodeDecodeError:
                                temp_end += 1
                        if best_split_byte != tentative_end_byte:
                            break
                except UnicodeDecodeError:
                    continue

            if best_split_byte == tentative_end_byte:
                search_start = max(tentative_end_byte - 500, start_byte)
                for i in range(tentative_end_byte - 1, search_start, -1):
                    if text_bytes[i] in (ord(" "), ord("\n")):
                        best_split_byte = i + 1
                        break

            final_split_byte = min(best_split_byte, text_len_bytes)
            if final_split_byte <= start_byte:
                final_split_byte = tentative_end_byte

            try:
                chunk_str = text_bytes[start_byte:final_split_byte].decode("utf-8")
                chunks.append(chunk_str)
            except UnicodeDecodeError as e:
                print(
                    f"Warning: UnicodeDecodeError at chunk boundary. Adjusting split. Error: {e}"
                )
                adjusted_split = final_split_byte
                while adjusted_split > start_byte:
                    try:
                        chunk_str = text_bytes[start_byte:adjusted_split].decode(
                            "utf-8"
                        )
                        chunks.append(chunk_str)
                        final_split_byte = adjusted_split
                        break
                    except UnicodeDecodeError:
                        adjusted_split -= 1
                if adjusted_split <= start_byte:
                    print("Warning: Could not find valid UTF-8 split, forcing split.")
                    chunk_str = text_bytes[start_byte:final_split_byte].decode(
                        "utf-8", errors="ignore"
                    )
                    chunks.append(chunk_str)

            start_byte = final_split_byte
            while start_byte < text_len_bytes and text_bytes[start_byte] in (
                ord(" "),
                ord("\n"),
                ord("\t"),
            ):
                start_byte += 1

        return chunks

    def analyze_text(self, text: str) -> Dict[str, Any]:
        """Analyze text using SudachiPy, handling large inputs by chunking based on bytes."""
        chunks = self._chunk_text(text, self.MAX_CHUNK_SIZE_BYTES)

        combined_pos_categories = defaultdict(list)
        combined_unknown_words = []
        combined_word_frequencies = Counter()
        combined_all_nouns = []
        total_tokens = 0

        for i, chunk in enumerate(chunks):
            try:
                chunk_results = self._analyze_chunk(chunk)
                total_tokens += chunk_results["total_tokens"]

                for pos, tokens in chunk_results["pos_categories"].items():
                    combined_pos_categories[pos].extend(tokens)

                combined_unknown_words.extend(chunk_results["unknown_words"])
                combined_word_frequencies.update(chunk_results["word_frequencies"])
                combined_all_nouns.extend(chunk_results["all_nouns"])

            except Exception as e:
                print(
                    f"Warning: Error analyzing chunk {i+1}/{len(chunks)} with SudachiPy: {e}"
                )
                continue

        unique_unknown = {}
        for word_info in combined_unknown_words:
            word = word_info["word"]
            if word not in unique_unknown:
                total_freq_for_word = combined_word_frequencies.get(
                    word, word_info["frequency"]
                )
                unique_unknown[word] = {
                    "word": word,
                    "pos": word_info["pos"],
                    "reading": word_info.get("reading", ""),
                    "dictionary_form": word_info.get("dictionary_form", ""),
                    "frequency": total_freq_for_word,
                    "context": word_info.get("context", "technical/unknown"),
                }

        unknown_words_list = sorted(
            [
                info
                for info in unique_unknown.values()
                if info["word"] in combined_word_frequencies
            ],
            key=lambda x: combined_word_frequencies[x["word"]],
            reverse=True,
        )

        top_word_freq = dict(combined_word_frequencies.most_common(50))

        pos_summary = {
            pos: len(words) for pos, words in combined_pos_categories.items()
        }

        return {
            "analyzer": self.name,
            "total_tokens": total_tokens,
            "unique_words": len(combined_word_frequencies),
            "unknown_words": unknown_words_list,
            "pos_categories": dict(combined_pos_categories),
            "all_nouns": combined_all_nouns,
            "word_frequencies": top_word_freq,
            "pos_summary": pos_summary,
        }

    def _analyze_chunk(self, chunk_text: str) -> Dict[str, Any]:
        """Analyze a single text chunk using SudachiPy."""
        tokens = self.tokenizer_obj.tokenize(chunk_text, self.mode)

        pos_categories = defaultdict(list)
        unknown_words = []
        word_frequencies = Counter()
        all_nouns = []

        for token in tokens:
            surface = token.surface()
            pos = token.part_of_speech()
            reading = token.reading_form()
            dictionary_form = token.dictionary_form()

            word_frequencies[surface] += 1

            main_pos = pos[0] if pos else "UNKNOWN"

            token_info = {
                "surface": surface,
                "reading": reading,
                "dictionary_form": dictionary_form,
                "pos": main_pos,
                "full_pos": pos,
                "frequency": word_frequencies[surface],
            }

            pos_categories[main_pos].append(token_info)

            if "名詞" in main_pos:
                all_nouns.append(token_info)

            if self._is_unknown_word(token, surface, reading, dictionary_form, pos):
                unknown_words.append(
                    {
                        "word": surface,
                        "pos": main_pos,
                        "reading": reading,
                        "dictionary_form": dictionary_form,
                        "frequency": word_frequencies[surface],
                        "context": "technical/unknown",
                    }
                )

        return {
            "total_tokens": len(tokens),
            "pos_categories": dict(pos_categories),
            "unknown_words": unknown_words,
            "all_nouns": all_nouns,
            "word_frequencies": dict(word_frequencies),
        }

    def get_unknown_words(self, input_source: str, is_file: bool = True) -> List[str]:
        """Extract just the unknown words list."""
        if is_file:
            text = self.load_document(input_source)
        else:
            text = self.preprocess_text(input_source)

        results = self.analyze_text(text)
        return [word_info["word"] for word_info in results["unknown_words"]]


class MeCabJumanDocumentAnalyzer(BaseDocumentAnalyzer):
    """MeCab + Juman++/KNP based document analyzer."""

    def _initialize_mecab(self, use_neologd: bool, custom_dict_path: Optional[str]):
        """Initialize MeCab with appropriate dictionary."""
        if custom_dict_path:
            mecab_option = f"-d {custom_dict_path}"
        elif use_neologd:
            neologd_paths = [
                "/usr/lib/x86_64-linux-gnu/mecab/dic/mecab-ipadic-neologd",
                "/opt/homebrew/lib/mecab/dic/mecab-ipadic-neologd",
                "/usr/local/lib/mecab/dic/mecab-ipadic-neologd",
                "/var/lib/mecab/dic/ipadic-utf8",
            ]

            mecab_option = ""
            found_dict = None
            for path in neologd_paths:
                if os.path.exists(path):
                    mecab_option = f"-d {path}"
                    found_dict = path
                    print(f"Using MeCab dictionary: {path}")
                    break

            if not mecab_option:
                print("Warning: neologd not found, using default dictionary")
        else:
            mecab_option = ""

        return MeCab.Tagger(mecab_option)

    def analyze_text(self, text: str) -> Dict[str, Any]:
        """Analyze text using MeCab and optionally Juman++/KNP."""
        mecab_result = self._analyze_with_mecab(text)

        juman_result = {}
        if self.use_juman:
            juman_result = self._analyze_with_juman(text)

        knp_result = {}
        if self.use_knp:
            knp_result = self._analyze_with_knp(text)

        unknown_words = self._find_unknown_words(mecab_result, juman_result, knp_result)

        return {
            "analyzer": self.name,
            "total_tokens": mecab_result.get("total_tokens", 0),
            "unique_words": len(
                set(t["surface"] for t in mecab_result.get("tokens", []))
            ),
            "unknown_words": unknown_words,
            "mecab_analysis": mecab_result,
            "juman_analysis": juman_result,
            "knp_analysis": knp_result,
            "all_nouns": self._extract_all_nouns(mecab_result, juman_result),
        }

    def _analyze_with_mecab(self, text: str) -> Dict[str, Any]:
        """Analyze text with MeCab."""
        result = self.mecab.parse(text)
        lines = result.strip().split("\n")[:-1]

        tokens = []
        pos_categories = defaultdict(list)
        word_frequencies = Counter()

        for line in lines:
            if "\t" not in line:
                continue

            surface, features = line.split("\t", 1)
            feature_parts = features.split(",")

            word_frequencies[surface] += 1

            if len(feature_parts) >= 7:
                pos = feature_parts[0]
                token_info = {
                    "surface": surface,
                    "pos": pos,
                    "pos_detail1": feature_parts[1] if len(feature_parts) > 1 else "*",
                    "base_form": (
                        feature_parts[6] if feature_parts[6] != "*" else surface
                    ),
                    "reading": (
                        feature_parts[7]
                        if len(feature_parts) > 7 and feature_parts[7] != "*"
                        else surface
                    ),
                    "frequency": word_frequencies[surface],
                }

                tokens.append(token_info)
                pos_categories[pos].append(token_info)

        return {
            "tokens": tokens,
            "pos_categories": dict(pos_categories),
            "total_tokens": len(tokens),
            "word_frequencies": dict(word_frequencies.most_common(50)),
        }

    def _extract_compounds_from_knp(self, knp_result):
        """Extract compound terms from KNP analysis."""
        compounds = []

        for bnst in knp_result.bnst_list():
            morphemes = [mrph.midasi for mrph in bnst.mrph_list()]
            if len(morphemes) > 1:
                pos_list = [mrph.hinsi for mrph in bnst.mrph_list()]
                if any("名詞" in pos for pos in pos_list):
                    compound_surface = "".join(morphemes)
                    compounds.append(
                        {
                            "compound": compound_surface,
                            "parts": morphemes,
                            "pos_sequence": pos_list,
                        }
                    )

        return compounds

    def _find_unknown_words(
        self, mecab_result: Dict, juman_result: Dict, knp_result: Dict
    ) -> List[Dict]:
        """Find unknown words by analyzing MeCab results."""
        unknown_words = []
        word_freq = Counter()

        for token in mecab_result.get("tokens", []):
            word_freq[token["surface"]] += 1

        for token in mecab_result.get("tokens", []):
            if self._is_mecab_unknown(token):
                unknown_words.append(
                    {
                        "word": token["surface"],
                        "pos": token["pos"],
                        "frequency": word_freq[token["surface"]],
                        "reading": token["reading"],
                        "context": "technical/unknown",
                    }
                )

        for compound in knp_result.get("compound_terms", []):
            if self._is_likely_technical_compound(compound["compound"]):
                unknown_words.append(
                    {
                        "word": compound["compound"],
                        "pos": "compound",
                        "frequency": 1,
                        "reading": compound["compound"],
                        "context": "compound_term",
                    }
                )

        unique_unknown = {}
        for word_info in unknown_words:
            word = word_info["word"]
            if word not in unique_unknown:
                unique_unknown[word] = word_info
            else:
                unique_unknown[word]["frequency"] = word_freq[word]

        return sorted(
            unique_unknown.values(), key=lambda x: x["frequency"], reverse=True
        )

    def _is_mecab_unknown(self, token_info: Dict) -> bool:
        """Determine if a MeCab token represents an unknown word."""
        surface = token_info["surface"]
        pos = token_info["pos"]
        reading = token_info["reading"]

        if pos in ["記号", "補助記号"] or len(surface) <= 1:
            return False

        if re.search(r"^[0-9,\.]+$", surface):
            return False

        common_katakana = {
            "システム",
            "データ",
            "シート",
            "コンピュータ",
            "プログラム",
            "ソフト",
            "ハード",
            "サービス",
            "ユーザー",
            "クライアント",
            "サーバー",
            "ネットワーク",
            "インターネット",
            "ウェブ",
            "サイト",
            "ページ",
            "ファイル",
            "フォルダ",
            "メール",
            "メッセージ",
            "アプリ",
            "ソリューション",
            "テクノロジー",
            "デジタル",
            "オンライン",
            "ケース",
            "ゾーン",
            "スペース",
            "ターミナル",
            "ケーブル",
            "リスク",
            "トラブル",
            "トレンド",
            "ノイズ",
            "セキュリティ",
            "エンジニア",
            "ノウハウ",
            "エリア",
            "グリッド",
        }
        if surface in common_katakana:
            return False

        if re.search(r"^[a-zA-Z][a-zA-Z0-9_\-\.]*$", surface):
            if len(surface) <= 2 and surface.lower() not in [
                "ai",
                "it",
                "os",
                "db",
                "ui",
                "ux",
                "js",
                "jp",
            ]:
                return False
            return True

        if re.search(r"^[A-Z]{3,}$", surface):
            return True

        if re.search(r"^[0-9]+(\.[0-9]+)?[a-zA-Z]+$", surface):
            return True

        if re.search(r"[0-9]+[a-zA-Z]+|[a-zA-Z]+[0-9]+", surface) and len(surface) > 2:
            return True

        if reading == surface and re.search(r"[a-zA-Z]", surface):
            return True

        return False

    def _is_likely_technical_compound(self, compound: str) -> bool:
        """Check if a compound term is likely technical."""
        if re.search(r"[a-zA-Z]", compound):
            return True
        if re.search(r"^[A-Z]{3,}$", compound):
            return True
        return False

    def _extract_all_nouns(self, mecab_result: Dict, juman_result: Dict) -> List[Dict]:
        """Extract all nouns from both analyses."""
        all_nouns = []

        for pos, tokens in mecab_result.get("pos_categories", {}).items():
            if "名詞" in pos:
                all_nouns.extend(tokens)

        return all_nouns

    def __init__(
        self, use_neologd=True, mecab_dict_path=None, use_juman=True, use_knp=True
    ):
        super().__init__("MeCab+Juman+KNP")

        if not MECAB_AVAILABLE:
            raise ImportError("MeCab not available")

        self.mecab = self._initialize_mecab(use_neologd, mecab_dict_path)

        self.use_juman = use_juman and JUMAN_KNP_AVAILABLE
        self.use_knp = use_knp and JUMAN_KNP_AVAILABLE and self.use_juman

        self.juman = None
        if self.use_juman:
            try:
                self.juman = Juman()
                print("✓ Juman++ initialized successfully")
            except Exception as e:
                print(f"Warning: Could not initialize Juman++: {e}")
                self.use_juman = False
                self.use_knp = False

        self.knp = None
        if self.use_knp:
            try:
                self.knp = KNP()
                print("✓ KNP initialized successfully")
            except Exception as e:
                print(f"Warning: Could not initialize KNP: {e}")
                self.use_knp = False

    def _analyze_with_knp(self, text: str) -> Dict[str, Any]:
        """Analyze text with KNP for dependency parsing."""
        if not self.use_knp or self.knp is None:
            return {}

        try:
            result = self.knp.parse(text)

            bunsetsu_list = []
            for bnst in result.bnst_list():
                bunsetsu_info = {
                    "bunsetsu_id": bnst.bnst_id,
                    "parent_id": bnst.parent_id if bnst.parent_id != -1 else None,
                    "surface": "".join([mrph.midasi for mrph in bnst.mrph_list()]),
                    "morphemes": [mrph.midasi for mrph in bnst.mrph_list()],
                    "features": bnst.fstring if hasattr(bnst, "fstring") else None,
                }
                bunsetsu_list.append(bunsetsu_info)

            compound_terms = self._extract_compounds_from_knp(result)

            return {
                "bunsetsu_list": bunsetsu_list,
                "compound_terms": compound_terms,
                "total_bunsetsu": len(bunsetsu_list),
            }

        except Exception as e:
            print(f"KNP analysis error: {e}")
            return {}

    def _analyze_with_juman(self, text: str) -> Dict[str, Any]:
        """Analyze text with Juman++."""
        if not self.use_juman or self.juman is None:
            return {}

        try:
            result = self.juman.analysis(text)
            tokens = []
            pos_categories = defaultdict(list)

            for mrph in result.mrph_list():
                token_info = {
                    "surface": mrph.midasi,
                    "pos": mrph.hinsi,
                    "pos_detail": mrph.bunrui,
                    "base_form": mrph.genkei,
                    "reading": mrph.yomi,
                }

                tokens.append(token_info)
                pos_categories[mrph.hinsi].append(token_info)

            return {
                "tokens": tokens,
                "pos_categories": dict(pos_categories),
                "total_tokens": len(tokens),
            }

        except Exception as e:
            print(f"Juman++ analysis error: {e}")
            return {}

    def get_unknown_words(self, input_source: str, is_file: bool = True) -> List[str]:
        """Extract just the unknown words list."""
        if is_file:
            text = self.load_document(input_source)
        else:
            text = self.preprocess_text(input_source)

        results = self.analyze_text(text)
        return [word_info["word"] for word_info in results["unknown_words"]]


class DocumentAnalyzerComparison:
    """Class to compare results from different analyzers."""

    def __init__(self):
        self.analyzers = []

    def add_analyzer(self, analyzer: BaseDocumentAnalyzer):
        """Add an analyzer to the comparison."""
        self.analyzers.append(analyzer)

    def compare_analyses(
        self, input_source: str, is_file: bool = True
    ) -> Dict[str, Any]:
        """Compare analyses from all configured analyzers."""
        results = {}
        all_unknown_words = {}

        for analyzer in self.analyzers:
            try:
                analysis = analyzer.analyze_document(input_source, is_file)
                results[analyzer.name] = analysis

                unknown_words = analysis.get("unknown_words", [])
                for word_info in unknown_words:
                    if isinstance(word_info, dict):
                        word = word_info.get("word", "")
                        freq = word_info.get("frequency", 0)
                    else:
                        word = str(word_info)
                        freq = 1

                    if word not in all_unknown_words:
                        all_unknown_words[word] = {
                            "word": word,
                            "found_in": [],
                            "frequencies": {},
                            "total_frequency": 0,
                        }

                    all_unknown_words[word]["found_in"].append(analyzer.name)
                    all_unknown_words[word]["frequencies"][analyzer.name] = freq
                    all_unknown_words[word]["total_frequency"] += freq

            except Exception as e:
                print(f"Error with {analyzer.name}: {e}")
                results[analyzer.name] = {"error": str(e)}

        comparison_summary = {
            "analyzers_used": [a.name for a in self.analyzers],
            "individual_results": results,
            "combined_unknown_words": sorted(
                all_unknown_words.values(),
                key=lambda x: x["total_frequency"],
                reverse=True,
            ),
            "consensus_unknown": [
                word
                for word, info in all_unknown_words.items()
                if len(info["found_in"]) > 1
            ],
            "unique_to_analyzer": {},
        }

        for analyzer in self.analyzers:
            analyzer_words = set()
            if analyzer.name in results and "unknown_words" in results[analyzer.name]:
                for word_info in results[analyzer.name]["unknown_words"]:
                    if isinstance(word_info, dict):
                        analyzer_words.add(word_info.get("word", ""))
                    else:
                        analyzer_words.add(str(word_info))

            other_analyzer_words = set()
            for other_analyzer in self.analyzers:
                if (
                    other_analyzer.name != analyzer.name
                    and other_analyzer.name in results
                ):
                    if "unknown_words" in results[other_analyzer.name]:
                        for word_info in results[other_analyzer.name]["unknown_words"]:
                            if isinstance(word_info, dict):
                                other_analyzer_words.add(word_info.get("word", ""))
                            else:
                                other_analyzer_words.add(str(word_info))

            unique_words = analyzer_words - other_analyzer_words
            comparison_summary["unique_to_analyzer"][analyzer.name] = list(unique_words)

        return comparison_summary

    def save_comparison(self, comparison_results: Dict[str, Any], output_path: str):
        """Save comparison results to file."""
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("=== Document Analyzer Comparison Results ===\n\n")

            f.write(
                f"Analyzers used: {', '.join(comparison_results['analyzers_used'])}\n\n"
            )

            f.write(
                f"=== COMBINED UNKNOWN WORDS ({len(comparison_results['combined_unknown_words'])}) ===\n"
            )
            for word_info in comparison_results["combined_unknown_words"]:
                f.write(f"Word: {word_info['word']}\n")
                f.write(f"  Found in: {', '.join(word_info['found_in'])}\n")
                f.write(f"  Total frequency: {word_info['total_frequency']}\n")
                for analyzer, freq in word_info["frequencies"].items():
                    f.write(f"  {analyzer}: {freq}\n")
                f.write("-" * 40 + "\n")

            f.write(
                f"\n=== CONSENSUS UNKNOWN WORDS ({len(comparison_results['consensus_unknown'])}) ===\n"
            )
            for word in comparison_results["consensus_unknown"]:
                f.write(f"- {word}\n")

            f.write(f"\n=== ANALYZER-SPECIFIC WORDS ===\n")
            for analyzer, unique_words in comparison_results[
                "unique_to_analyzer"
            ].items():
                f.write(f"\n{analyzer} only ({len(unique_words)}):\n")
                for word in unique_words:
                    f.write(f"  - {word}\n")


def main():
    """Example usage and runner code."""
    print("Technical Document Analyzer - Comparison Tool")
    print("=" * 50)

    file_path = "output.md"

    comparison = DocumentAnalyzerComparison()

    if SUDACHIPY_AVAILABLE:
        try:
            sudachi_analyzer = SudachiDocumentAnalyzer()
            comparison.add_analyzer(sudachi_analyzer)
            print("✓ Added SudachiPy analyzer")
        except Exception as e:
            print(f"✗ Could not initialize SudachiPy analyzer: {e}")

    if MECAB_AVAILABLE:
        try:
            mecab_analyzer = MeCabJumanDocumentAnalyzer(
                use_neologd=True, use_juman=True, use_knp=True
            )
            comparison.add_analyzer(mecab_analyzer)
            print("✓ Added MeCab+Juman+KNP analyzer")
        except Exception as e:
            print(f"✗ Could not initialize MeCab analyzer: {e}")

    if not comparison.analyzers:
        print("No analyzers available. Please install required libraries.")
        return

    print(f"\nAnalyzing document with {len(comparison.analyzers)} analyzer(s)...")
    results = comparison.compare_analyses(file_path, is_file=True)

    print(f"\n=== COMPARISON RESULTS ===")
    print(f"Total unique unknown words found: {len(results['combined_unknown_words'])}")
    print(f"Words found by multiple analyzers: {len(results['consensus_unknown'])}")

    print(f"\nTop 10 unknown words by frequency:")
    for word_info in results["combined_unknown_words"]:
        f_list = [f"{a}:{f}" for a, f in word_info["frequencies"].items()]
        print(
            f"  {word_info['word']} (found in: {', '.join(word_info['found_in'])}) [{', '.join(f_list)}]"
        )

    print(f"\nConsensus unknown words (found by multiple analyzers):")
    for word in results["consensus_unknown"]:
        print(f"  - {word}")

    print(f"\nAnalyzer-specific findings:")
    for analyzer, unique_words in results["unique_to_analyzer"].items():
        print(f"  {analyzer} only: {len(unique_words)} words")
        if unique_words:
            print(f"    Examples: {', '.join(unique_words)}")

    comparison.save_comparison(results, "analyzer_comparison.txt")
    print(f"\nDetailed results saved to: analyzer_comparison.txt")

    if comparison.analyzers:
        for analyzer in comparison.analyzers:
            simple_unknown = analyzer.get_unknown_words(file_path)
            print(f"\nSimple unknown words list from {analyzer.name}:")
            for i, word in enumerate(simple_unknown, 1):
                print(f"  {i:2d}. {word}")


if __name__ == "__main__":
    main()
