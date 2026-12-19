from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

try:
    from tree_sitter import Language, Node, Parser
except ImportError:  # pragma: no cover - optional at import time
    Language = None  # type: ignore[assignment]
    Node = object  # type: ignore[assignment,misc]
    Parser = None  # type: ignore[assignment]


DEFAULT_MAX_CHUNK_CHARS = 1800
DEFAULT_FALLBACK_CHUNK_CHARS = 1500
DEFAULT_FALLBACK_OVERLAP_LINES = 8
MAX_FILE_BYTES = 1_500_000

IGNORED_DIRS = frozenset({
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
    ".next",
    ".nuxt",
    "coverage",
    "target",
})

IGNORED_FILENAMES = frozenset({
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "Cargo.lock",
    "uv.lock",
    "composer.lock",
    "Gemfile.lock",
})

SUPPORTED_EXTENSIONS = frozenset({
    ".c", ".h", ".cpp", ".hpp", ".cc", ".cxx", ".hh",
    ".rs", ".go", ".swift", ".kt", ".kts", ".java", ".cs", ".m", ".mm",
    ".py", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx",
    ".rb", ".php", ".lua", ".pl", ".sh", ".bash", ".zsh", ".ps1", ".r", ".jl", ".dart",
    ".html", ".css", ".scss", ".sass", ".json", ".yaml", ".yml", ".toml", ".xml", ".sql",
    ".graphql", ".md", ".rst", ".cmake",
})

SUPPORTED_FILENAMES = frozenset({
    "Dockerfile",
    "Makefile",
    "CMakeLists.txt",
    "docker-compose.yaml",
    "docker-compose.yml",
    "requirements.txt",
})


@dataclass(frozen=True)
class ASTChunk:
    vector_id: str
    repo_id: str
    file_path: str
    symbol_name: str
    symbol_type: str
    content_hash: str
    start_line: int
    end_line: int
    content: str
    language: str
    parser_backend: str
    parent_symbol: str = ""
    chunk_part: int = 0
    chunk_parts: int = 1
    metadata: dict = field(default_factory=dict)

    @property
    def qualified_name(self) -> str:
        if self.parent_symbol and self.symbol_name and not self.symbol_name.startswith(f"{self.parent_symbol}."):
            return f"{self.parent_symbol}.{self.symbol_name}"
        return self.symbol_name

    @property
    def embedding_text(self) -> str:
        header = (
            f"File: {self.file_path}\n"
            f"Language: {self.language}\n"
            f"Symbol: {self.qualified_name} ({self.symbol_type})\n"
            f"Lines: {self.start_line}-{self.end_line}\n"
        )
        return f"{header}\n{self.content}"

    def to_metadata(self) -> dict:
        meta = {
            "repo_id": self.repo_id,
            "file_path": self.file_path,
            "file_name": Path(self.file_path).name,
            "language": self.language,
            "symbol_name": self.symbol_name,
            "qualified_name": self.qualified_name,
            "symbol_type": self.symbol_type,
            "parent_symbol": self.parent_symbol,
            "start_line": int(self.start_line),
            "end_line": int(self.end_line),
            "content_hash": self.content_hash,
            "parser_backend": self.parser_backend,
            "chunk_part": int(self.chunk_part),
            "chunk_parts": int(self.chunk_parts),
        }
        if self.metadata:
            for k, v in self.metadata.items():
                if v is not None:
                    meta[k] = v
        return meta


@dataclass(frozen=True)
class LanguageSpec:
    name: str
    module_name: str
    attr_name: str
    extensions: tuple[str, ...]
    container_types: frozenset[str] = frozenset()
    symbol_types: frozenset[str] = frozenset()
    decorator_wrapper_types: frozenset[str] = frozenset()
    export_wrapper_types: frozenset[str] = frozenset()


LANGUAGE_SPECS: tuple[LanguageSpec, ...] = (
    LanguageSpec(
        name="python",
        module_name="tree_sitter_python",
        attr_name="language",
        extensions=(".py",),
        container_types=frozenset({"class_definition"}),
        symbol_types=frozenset({"function_definition", "class_definition"}),
        decorator_wrapper_types=frozenset({"decorated_definition"}),
    ),
    LanguageSpec(
        name="javascript",
        module_name="tree_sitter_javascript",
        attr_name="language",
        extensions=(".js", ".jsx", ".mjs", ".cjs"),
        container_types=frozenset({"class_declaration", "class"}),
        symbol_types=frozenset({
            "function_declaration",
            "generator_function_declaration",
            "class_declaration",
            "method_definition",
        }),
        export_wrapper_types=frozenset({"export_statement"}),
    ),
    LanguageSpec(
        name="typescript",
        module_name="tree_sitter_typescript",
        attr_name="language_typescript",
        extensions=(".ts",),
        container_types=frozenset({"class_declaration", "interface_declaration", "abstract_class_declaration"}),
        symbol_types=frozenset({
            "function_declaration",
            "generator_function_declaration",
            "class_declaration",
            "abstract_class_declaration",
            "interface_declaration",
            "type_alias_declaration",
            "enum_declaration",
            "method_definition",
        }),
        export_wrapper_types=frozenset({"export_statement"}),
    ),
    LanguageSpec(
        name="tsx",
        module_name="tree_sitter_typescript",
        attr_name="language_tsx",
        extensions=(".tsx",),
        container_types=frozenset({"class_declaration", "interface_declaration", "abstract_class_declaration"}),
        symbol_types=frozenset({
            "function_declaration",
            "generator_function_declaration",
            "class_declaration",
            "abstract_class_declaration",
            "interface_declaration",
            "type_alias_declaration",
            "enum_declaration",
            "method_definition",
        }),
        export_wrapper_types=frozenset({"export_statement"}),
    ),
    LanguageSpec(
        name="c",
        module_name="tree_sitter_c",
        attr_name="language",
        extensions=(".c", ".h"),
        container_types=frozenset(),
        symbol_types=frozenset({"function_definition", "struct_specifier", "enum_specifier", "type_definition"}),
    ),
    LanguageSpec(
        name="cpp",
        module_name="tree_sitter_cpp",
        attr_name="language",
        extensions=(".cpp", ".hpp", ".cc", ".cxx", ".hh"),
        container_types=frozenset({"class_specifier", "struct_specifier", "namespace_definition"}),
        symbol_types=frozenset({
            "function_definition",
            "class_specifier",
            "struct_specifier",
            "enum_specifier",
            "namespace_definition",
            "template_declaration",
        }),
    ),
    LanguageSpec(
        name="go",
        module_name="tree_sitter_go",
        attr_name="language",
        extensions=(".go",),
        container_types=frozenset(),
        symbol_types=frozenset({"function_declaration", "method_declaration", "type_declaration"}),
    ),
    LanguageSpec(
        name="rust",
        module_name="tree_sitter_rust",
        attr_name="language",
        extensions=(".rs",),
        container_types=frozenset({"impl_item", "trait_item"}),
        symbol_types=frozenset({
            "function_item",
            "struct_item",
            "enum_item",
            "trait_item",
            "impl_item",
            "type_item",
            "mod_item",
        }),
    ),
    LanguageSpec(
        name="java",
        module_name="tree_sitter_java",
        attr_name="language",
        extensions=(".java",),
        container_types=frozenset({"class_declaration", "interface_declaration", "enum_declaration", "record_declaration"}),
        symbol_types=frozenset({
            "class_declaration",
            "interface_declaration",
            "enum_declaration",
            "record_declaration",
            "method_declaration",
            "constructor_declaration",
        }),
    ),
)

EXT_TO_SPEC: dict[str, LanguageSpec] = {
    ext: spec for spec in LANGUAGE_SPECS for ext in spec.extensions
}

EXTENSION_LANGUAGE_NAMES: dict[str, str] = {
    **{ext: spec.name for ext, spec in EXT_TO_SPEC.items()},
    ".md": "markdown",
    ".rst": "rst",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".xml": "xml",
    ".sql": "sql",
    ".html": "html",
    ".css": "css",
    ".scss": "scss",
    ".sass": "sass",
    ".sh": "shell",
    ".bash": "shell",
    ".zsh": "shell",
    ".graphql": "graphql",
    ".cmake": "cmake",
    ".rb": "ruby",
    ".php": "php",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".swift": "swift",
    ".cs": "csharp",
    ".dart": "dart",
    ".r": "r",
    ".jl": "julia",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_rel_path(path: str | Path) -> str:
    return Path(path).as_posix().lstrip("./")


def make_vector_id(
    repo_id: str,
    file_path: str,
    symbol_type: str,
    symbol_name: str,
    content_hash: str,
    occurrence: int = 0,
    part_index: int = 0,
) -> str:
    """Create a deterministic, ASCII-safe vector ID invariant to pure line shifts."""
    key = f"{repo_id}|{file_path}|{symbol_type}|{symbol_name}|{content_hash}|{occurrence}|{part_index}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    safe_repo = re.sub(r"[^a-zA-Z0-9_-]+", "_", repo_id).strip("_")[:24] or "repo"
    return f"{safe_repo}:{digest}"


def is_eligible_file(path: Path, repo_root: Path | None = None) -> bool:
    if not path.is_file():
        return False
    if repo_root is not None:
        try:
            rel_parts = path.resolve().relative_to(repo_root.resolve()).parts
        except ValueError:
            return False
        if any(part in IGNORED_DIRS for part in rel_parts[:-1]):
            return False
    name = path.name
    if name in IGNORED_FILENAMES:
        return False
    if name in SUPPORTED_FILENAMES or name.startswith("Dockerfile"):
        pass
    elif path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return False
    try:
        if path.stat().st_size == 0 or path.stat().st_size > MAX_FILE_BYTES:
            return False
    except OSError:
        return False
    return True


def is_probably_binary(data: bytes) -> bool:
    if not data:
        return False
    return b"\x00" in data[:8192]


def detect_language(file_path: str | Path) -> str:
    path = Path(file_path)
    if path.name.startswith("Dockerfile"):
        return "dockerfile"
    if path.name == "CMakeLists.txt":
        return "cmake"
    if path.name == "Makefile":
        return "makefile"
    return EXTENSION_LANGUAGE_NAMES.get(path.suffix.lower(), "text")


class _ParserCache:
    """Lazy cache of compiled tree-sitter Parsers keyed by language name."""

    def __init__(self) -> None:
        self._parsers: dict[str, Optional[Parser]] = {}

    def get(self, spec: LanguageSpec) -> Optional[Parser]:
        if spec.name in self._parsers:
            return self._parsers[spec.name]

        parser: Optional[Parser] = None
        if Parser is not None and Language is not None:
            try:
                module = __import__(spec.module_name)
                lang_fn: Callable = getattr(module, spec.attr_name)
                lang = Language(lang_fn())
                try:
                    parser = Parser(lang)
                except TypeError:  # tree-sitter < 0.22 fallback
                    parser = Parser()
                    parser.set_language(lang)
            except Exception:
                parser = None

        self._parsers[spec.name] = parser
        return parser


_PARSER_CACHE = _ParserCache()


def _node_text(source_bytes: bytes, node: Node) -> str:
    return source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _extract_c_declarator_name(node: Node, source_bytes: bytes) -> Optional[str]:
    if node is None:
        return None
    if node.type in ("identifier", "field_identifier", "type_identifier"):
        return _node_text(source_bytes, node).strip()
    decl = node.child_by_field_name("declarator")
    if decl is not None:
        found = _extract_c_declarator_name(decl, source_bytes)
        if found:
            return found
    for child in node.named_children:
        if child.type in (
            "identifier",
            "field_identifier",
            "qualified_identifier",
            "function_declarator",
            "pointer_declarator",
            "reference_declarator",
            "type_identifier",
        ):
            if child.type == "qualified_identifier":
                return _node_text(source_bytes, child).strip()
            found = _extract_c_declarator_name(child, source_bytes)
            if found:
                return found
    return None


def _extract_symbol_name(node: Node, source_bytes: bytes, spec: LanguageSpec) -> str:
    # Handle Go type_declaration: type Foo struct { ... }
    if spec.name == "go" and node.type == "type_declaration":
        for child in node.named_children:
            if child.type == "type_spec":
                name_node = child.child_by_field_name("name")
                if name_node is not None:
                    return _node_text(source_bytes, name_node).strip()

    # Handle Rust impl_item: impl Foo or impl Trait for Foo
    if spec.name == "rust" and node.type == "impl_item":
        type_node = node.child_by_field_name("type")
        trait_node = node.child_by_field_name("trait")
        if type_node is not None:
            tname = _node_text(source_bytes, type_node).strip()
            if trait_node is not None:
                return f"{_node_text(source_bytes, trait_node).strip()} for {tname}"
            return tname

    # Handle C / C++ declarator chains (e.g., CJSON_PUBLIC(cJSON *) cJSON_Parse(...))
    if spec.name in ("c", "cpp") and node.type in ("function_definition", "type_definition"):
        decl = node.child_by_field_name("declarator")
        name = _extract_c_declarator_name(decl, source_bytes) if decl is not None else None
        if name:
            return name
        if node.type == "type_definition":
            for child in reversed(node.named_children):
                if child.type == "type_identifier":
                    return _node_text(source_bytes, child).strip()

    # Handle C++ template_declaration wrapping function/class/struct
    if spec.name == "cpp" and node.type == "template_declaration":
        for child in node.named_children:
            if child.type in ("function_definition", "class_specifier", "struct_specifier"):
                return _extract_symbol_name(child, source_bytes, spec)

    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return _node_text(source_bytes, name_node).strip()

    for child in node.named_children:
        if child.type in ("identifier", "type_identifier", "property_identifier"):
            return _node_text(source_bytes, child).strip()

    return f"anonymous_{node.start_point[0] + 1}"


def _classify_symbol_type(node_type: str) -> str:
    mapping = {
        "function_definition": "function",
        "function_declaration": "function",
        "generator_function_declaration": "function",
        "function_item": "function",
        "arrow_function": "function",
        "function_expression": "function",
        "method_definition": "method",
        "method_declaration": "method",
        "constructor_declaration": "constructor",
        "class_definition": "class",
        "class_declaration": "class",
        "abstract_class_declaration": "class",
        "class_specifier": "class",
        "class": "class",
        "struct_specifier": "struct",
        "struct_item": "struct",
        "enum_specifier": "enum",
        "enum_declaration": "enum",
        "enum_item": "enum",
        "interface_declaration": "interface",
        "trait_item": "trait",
        "impl_item": "impl",
        "type_alias_declaration": "type",
        "type_declaration": "type",
        "type_definition": "type",
        "type_item": "type",
        "namespace_definition": "namespace",
        "mod_item": "module",
        "record_declaration": "record",
        "template_declaration": "template",
    }
    return mapping.get(node_type, node_type)


def _leading_comment_start_line(node: Node, source_lines: list[str]) -> int:
    """Include contiguous single-line / block comments immediately preceding a symbol."""
    start_idx = node.start_point[0]
    cur = start_idx - 1
    in_block = False
    while cur >= 0:
        stripped = source_lines[cur].strip()
        if not stripped:
            break
        if stripped.startswith(("#", "//", "*")) or stripped.startswith("/*") or stripped.endswith("*/"):
            start_idx = cur
            if stripped.endswith("*/") and not stripped.startswith("/*"):
                in_block = True
            elif in_block and stripped.startswith("/*"):
                in_block = False
            cur -= 1
            continue
        if in_block:
            start_idx = cur
            cur -= 1
            continue
        break
    return start_idx + 1  # 1-indexed


_REACT_HOOK_WRAPPERS = frozenset({"useCallback", "memo", "forwardRef"})


def _unwrap_js_callable(value_node: Node) -> Optional[Node]:
    if value_node.type in ("arrow_function", "function_expression", "function"):
        return value_node
    if value_node.type == "call_expression":
        fn = value_node.child_by_field_name("function")
        args = value_node.child_by_field_name("arguments")
        if fn is not None and args is not None and fn.text.decode("utf-8", errors="replace") in _REACT_HOOK_WRAPPERS:
            for arg in args.named_children:
                if arg.type in ("arrow_function", "function_expression", "function"):
                    return arg
    return None


def _find_js_callable_declarator(node: Node) -> list[tuple[str, Node]]:
    """Extract const/let/var foo = () => {...}, function(...) {...}, or useCallback(() => {...})."""
    results: list[tuple[str, Node]] = []
    if node.type not in ("lexical_declaration", "variable_declaration"):
        return results
    for child in node.named_children:
        if child.type != "variable_declarator":
            continue
        name_node = child.child_by_field_name("name")
        value_node = child.child_by_field_name("value")
        if name_node is None or value_node is None:
            continue
        if name_node.type == "identifier":
            callable_node = _unwrap_js_callable(value_node)
            if callable_node is not None:
                results.append((name_node.text.decode("utf-8", errors="replace"), callable_node))
    return results


@dataclass
class _RawSpan:
    symbol_name: str
    symbol_type: str
    start_line: int  # 1-indexed inclusive
    end_line: int    # 1-indexed inclusive
    parent_symbol: str = ""
    extra_metadata: dict = field(default_factory=dict)


class TreeSitterASTChunker:
    """AST-aware code chunker backed by Tree-sitter with line-window fallback."""

    def __init__(
        self,
        max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
        fallback_chunk_chars: int = DEFAULT_FALLBACK_CHUNK_CHARS,
        fallback_overlap_lines: int = DEFAULT_FALLBACK_OVERLAP_LINES,
    ) -> None:
        self.max_chunk_chars = max(256, max_chunk_chars)
        self.fallback_chunk_chars = max(256, fallback_chunk_chars)
        self.fallback_overlap_lines = max(0, fallback_overlap_lines)

    def chunk_text(
        self,
        text: str,
        file_path: str | Path,
        repo_id: str,
    ) -> list[ASTChunk]:
        rel_path = normalize_rel_path(file_path)
        language = detect_language(rel_path)
        spec = EXT_TO_SPEC.get(Path(rel_path).suffix.lower())
        normalized_text = text.replace("\r\n", "\n").replace("\r", "\n")
        if not normalized_text.strip():
            return []

        lines = normalized_text.split("\n")
        parser = _PARSER_CACHE.get(spec) if spec is not None else None

        if spec is not None and parser is not None:
            raw_spans = self._extract_tree_sitter_spans(normalized_text, lines, spec, parser)
            if raw_spans:
                return self._materialize_chunks(
                    lines=lines,
                    spans=raw_spans,
                    repo_id=repo_id,
                    file_path=rel_path,
                    language=language,
                    parser_backend="tree-sitter",
                )

        fallback_spans = self._extract_fallback_spans(lines)
        return self._materialize_chunks(
            lines=lines,
            spans=fallback_spans,
            repo_id=repo_id,
            file_path=rel_path,
            language=language,
            parser_backend="fallback",
        )

    def chunk_file(self, abs_path: Path, repo_root: Path, repo_id: str) -> list[ASTChunk]:
        data = abs_path.read_bytes()
        if is_probably_binary(data):
            return []
        text = data.decode("utf-8", errors="replace")
        rel_path = abs_path.resolve().relative_to(repo_root.resolve())
        return self.chunk_text(text=text, file_path=rel_path, repo_id=repo_id)

    def _extract_tree_sitter_spans(
        self,
        text: str,
        lines: list[str],
        spec: LanguageSpec,
        parser: Parser,
    ) -> list[_RawSpan]:
        source_bytes = text.encode("utf-8")
        tree = parser.parse(source_bytes)
        root = tree.root_node

        spans: list[_RawSpan] = []
        covered_lines: set[int] = set()

        def mark_covered(start_line: int, end_line: int) -> None:
            for ln in range(start_line, end_line + 1):
                covered_lines.add(ln)

        def emit_span(
            node: Node,
            symbol_name: str,
            symbol_type: str,
            parent_symbol: str = "",
            wrapper_node: Optional[Node] = None,
        ) -> None:
            anchor = wrapper_node if wrapper_node is not None else node
            start_line = _leading_comment_start_line(anchor, lines)
            end_line = anchor.end_point[0] + 1
            if end_line < start_line:
                return
            spans.append(
                _RawSpan(
                    symbol_name=symbol_name,
                    symbol_type=symbol_type,
                    start_line=start_line,
                    end_line=end_line,
                    parent_symbol=parent_symbol,
                )
            )
            mark_covered(start_line, end_line)

        def find_nested_js_handlers(func_node: Node, parent_name: str) -> list[_RawSpan]:
            """Extract named inner functions / arrow handlers from oversized JS/TS functions (e.g., React components)."""
            body = func_node.child_by_field_name("body")
            if body is None:
                return []
            nested: list[_RawSpan] = []
            for stmt in body.named_children:
                if stmt.type == "function_declaration":
                    nm = _extract_symbol_name(stmt, source_bytes, spec)
                    s_line = _leading_comment_start_line(stmt, lines)
                    e_line = stmt.end_point[0] + 1
                    nested.append(_RawSpan(nm, "function", s_line, e_line, parent_symbol=parent_name))
                elif stmt.type in ("lexical_declaration", "variable_declaration"):
                    for nm, _val in _find_js_callable_declarator(stmt):
                        s_line = _leading_comment_start_line(stmt, lines)
                        e_line = stmt.end_point[0] + 1
                        nested.append(_RawSpan(nm, "function", s_line, e_line, parent_symbol=parent_name))
            return nested

        def visit_container_body(body_node: Node, container_name: str) -> int:
            emitted = 0
            for member in body_node.named_children:
                emitted += visit_node(member, parent_symbol=container_name, inside_container=True)
            return emitted

        def visit_node(
            node: Node,
            parent_symbol: str = "",
            inside_container: bool = False,
            wrapper_node: Optional[Node] = None,
        ) -> int:
            # Unwrap Python decorators (@app.post(...))
            if node.type in spec.decorator_wrapper_types:
                for child in node.named_children:
                    if child.type in spec.symbol_types:
                        return visit_node(
                            child,
                            parent_symbol=parent_symbol,
                            inside_container=inside_container,
                            wrapper_node=node,
                        )
                return 0

            # Unwrap JS/TS export statements
            if node.type in spec.export_wrapper_types:
                count = 0
                for child in node.named_children:
                    count += visit_node(
                        child,
                        parent_symbol=parent_symbol,
                        inside_container=inside_container,
                        wrapper_node=node,
                    )
                return count

            # Handle JS/TS top-level arrow functions: const foo = () => { ... }
            if spec.name in ("javascript", "typescript", "tsx") and not inside_container:
                if node.type in ("lexical_declaration", "variable_declaration"):
                    callables = _find_js_callable_declarator(node)
                    if callables:
                        anchor = wrapper_node if wrapper_node is not None else node
                        for nm, val_node in callables:
                            span_text = _node_text(source_bytes, anchor)
                            if len(span_text) > self.max_chunk_chars:
                                nested = find_nested_js_handlers(val_node, nm)
                                if nested:
                                    spans.extend(nested)
                                    for ns in nested:
                                        mark_covered(ns.start_line, ns.end_line)
                            emit_span(node, nm, "function", parent_symbol=parent_symbol, wrapper_node=anchor)
                        return len(callables)

            # Check if this node is a tracked AST symbol
            if node.type in spec.symbol_types:
                sym_name = _extract_symbol_name(node, source_bytes, spec)
                sym_type = _classify_symbol_type(node.type)
                if inside_container and sym_type == "function":
                    sym_type = "method"

                # For container nodes (classes, traits, impls, namespaces, interfaces), emit methods individually
                # if the container itself is large so each method is directly retrievable.
                if node.type in spec.container_types:
                    anchor = wrapper_node if wrapper_node is not None else node
                    container_text = _node_text(source_bytes, anchor)
                    body = node.child_by_field_name("body")
                    if body is not None and len(container_text) > self.max_chunk_chars:
                        qualified = f"{parent_symbol}.{sym_name}" if parent_symbol else sym_name
                        member_count = visit_container_body(body, qualified)
                        if member_count > 0:
                            # Capture class header / docstring / fields before first member
                            first_member_line = min(
                                (s.start_line for s in spans if s.parent_symbol == qualified),
                                default=anchor.end_point[0] + 1,
                            )
                            header_start = _leading_comment_start_line(anchor, lines)
                            if first_member_line > header_start:
                                spans.append(
                                    _RawSpan(
                                        symbol_name=sym_name,
                                        symbol_type=f"{sym_type}_header",
                                        start_line=header_start,
                                        end_line=first_member_line - 1,
                                        parent_symbol=parent_symbol,
                                    )
                                )
                                mark_covered(header_start, first_member_line - 1)
                            return member_count
                    emit_span(node, sym_name, sym_type, parent_symbol=parent_symbol, wrapper_node=wrapper_node)
                    return 1

                # For oversized JS/TS/React functions, also emit nested named handlers (e.g., handleQuery)
                if spec.name in ("javascript", "typescript", "tsx"):
                    anchor = wrapper_node if wrapper_node is not None else node
                    fn_text = _node_text(source_bytes, anchor)
                    if len(fn_text) > self.max_chunk_chars:
                        nested = find_nested_js_handlers(node, sym_name)
                        if nested:
                            spans.extend(nested)
                            for ns in nested:
                                mark_covered(ns.start_line, ns.end_line)
                            # Also capture non-nested outer lines (JSX layout/return, state hooks)
                            nested_lines: set[int] = set()
                            for ns in nested:
                                nested_lines.update(range(ns.start_line, ns.end_line + 1))
                            outer_start = _leading_comment_start_line(anchor, lines)
                            outer_end = anchor.end_point[0] + 1
                            run_start: Optional[int] = None
                            for ln in range(outer_start, outer_end + 1):
                                if ln not in nested_lines and lines[ln - 1].strip():
                                    if run_start is None:
                                        run_start = ln
                                elif ln in nested_lines and run_start is not None:
                                    spans.append(
                                        _RawSpan(
                                            symbol_name=sym_name,
                                            symbol_type=sym_type,
                                            start_line=run_start,
                                            end_line=ln - 1,
                                            parent_symbol=parent_symbol,
                                        )
                                    )
                                    mark_covered(run_start, ln - 1)
                                    run_start = None
                            if run_start is not None:
                                spans.append(
                                    _RawSpan(
                                        symbol_name=sym_name,
                                        symbol_type=sym_type,
                                        start_line=run_start,
                                        end_line=outer_end,
                                        parent_symbol=parent_symbol,
                                    )
                                )
                                mark_covered(run_start, outer_end)
                            return 1 + len(nested)

                emit_span(node, sym_name, sym_type, parent_symbol=parent_symbol, wrapper_node=wrapper_node)
                return 1

            # Recurse into top-level blocks such as C preprocessor #ifdef / extern "C" wrappers
            if node.type in ("preproc_ifdef", "preproc_if", "preproc_else", "linkage_specification"):
                count = 0
                for child in node.named_children:
                    count += visit_node(child, parent_symbol=parent_symbol, inside_container=inside_container)
                return count

            return 0

        for child in root.named_children:
            visit_node(child)

        # Capture contiguous non-blank module-level code (imports, constants, route setup, etc.)
        run_start: Optional[int] = None
        last_non_blank: Optional[int] = None
        for idx in range(1, len(lines) + 1):
            if idx in covered_lines:
                if run_start is not None and last_non_blank is not None:
                    spans.append(_RawSpan("module_top_level", "module_top_level", run_start, last_non_blank))
                run_start = None
                last_non_blank = None
                continue
            if lines[idx - 1].strip():
                if run_start is None:
                    run_start = idx
                last_non_blank = idx
        if run_start is not None and last_non_blank is not None:
            spans.append(_RawSpan("module_top_level", "module_top_level", run_start, last_non_blank))

        spans.sort(key=lambda s: (s.start_line, s.end_line))
        return spans

    def _extract_fallback_spans(self, lines: list[str]) -> list[_RawSpan]:
        total = len(lines)
        if total == 0:
            return []
        spans: list[_RawSpan] = []
        start = 0
        while start < total:
            char_count = 0
            end = start
            while end < total:
                line_len = len(lines[end]) + 1
                if end > start and char_count + line_len > self.fallback_chunk_chars:
                    break
                char_count += line_len
                end += 1
            block_text = "\n".join(lines[start:end])
            if block_text.strip():
                spans.append(
                    _RawSpan(
                        symbol_name=f"block_{start + 1}_{end}",
                        symbol_type="fallback_block",
                        start_line=start + 1,
                        end_line=end,
                    )
                )
            if end >= total:
                break
            next_start = max(start + 1, end - self.fallback_overlap_lines)
            start = next_start
        return spans

    def _split_oversized_span(self, lines: list[str], span: _RawSpan) -> list[tuple[int, int, str]]:
        content = "\n".join(lines[span.start_line - 1:span.end_line])
        if len(content) <= self.max_chunk_chars:
            return [(span.start_line, span.end_line, content)]

        parts: list[tuple[int, int, str]] = []
        start_idx = span.start_line - 1
        limit_idx = span.end_line
        overlap = min(6, max(1, self.fallback_overlap_lines))

        while start_idx < limit_idx:
            char_count = 0
            end_idx = start_idx
            while end_idx < limit_idx:
                line_len = len(lines[end_idx]) + 1
                if end_idx > start_idx and char_count + line_len > self.max_chunk_chars:
                    break
                char_count += line_len
                end_idx += 1
            part_text = "\n".join(lines[start_idx:end_idx])
            if part_text.strip():
                parts.append((start_idx + 1, end_idx, part_text))
            if end_idx >= limit_idx:
                break
            start_idx = max(start_idx + 1, end_idx - overlap)
        return parts

    def _materialize_chunks(
        self,
        *,
        lines: list[str],
        spans: list[_RawSpan],
        repo_id: str,
        file_path: str,
        language: str,
        parser_backend: str,
    ) -> list[ASTChunk]:
        chunks: list[ASTChunk] = []
        seen_keys: dict[tuple[str, str, str], int] = {}

        for span in spans:
            parts = self._split_oversized_span(lines, span)
            total_parts = len(parts)
            for part_idx, (s_line, e_line, content) in enumerate(parts):
                stripped = content.strip()
                if not stripped:
                    continue
                content_hash = sha256_text(stripped)
                occ_key = (span.symbol_type, span.symbol_name, content_hash)
                occurrence = seen_keys.get(occ_key, 0)
                seen_keys[occ_key] = occurrence + 1
                vector_id = make_vector_id(
                    repo_id=repo_id,
                    file_path=file_path,
                    symbol_type=span.symbol_type,
                    symbol_name=span.symbol_name,
                    content_hash=content_hash,
                    occurrence=occurrence,
                    part_index=part_idx,
                )
                chunks.append(
                    ASTChunk(
                        vector_id=vector_id,
                        repo_id=repo_id,
                        file_path=file_path,
                        symbol_name=span.symbol_name,
                        symbol_type=span.symbol_type,
                        content_hash=content_hash,
                        start_line=s_line,
                        end_line=e_line,
                        content=content,
                        language=language,
                        parser_backend=parser_backend,
                        parent_symbol=span.parent_symbol,
                        chunk_part=part_idx,
                        chunk_parts=total_parts,
                        metadata=dict(span.extra_metadata),
                    )
                )
        return chunks


def collect_repo_files(repo_dir: str | Path) -> list[Path]:
    root = Path(repo_dir).resolve()
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
        current_dir = Path(dirpath)
        for filename in sorted(filenames):
            candidate = current_dir / filename
            if is_eligible_file(candidate, repo_root=root):
                files.append(candidate)
    return files
