import asyncio
from collections.abc import Callable
from hashlib import sha256
from importlib.metadata import version
import mimetypes
from pathlib import Path
from typing import Any, Literal

from docling.datamodel.accelerator_options import (
    AcceleratorDevice,
    AcceleratorOptions,
)
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.exceptions import ConversionError
from pydantic import BaseModel, ConfigDict, Field

from .quality import (
    ExtractionDiagnostic,
    classify_failure,
    diagnostics_from_errors,
    extract_headings,
    useful_text_length,
)
from .vision_candidates import (
    VisionCandidate,
    VisualAugmentationResult,
    classify_page,
    select_vision_candidates,
)


ConversionStatus = Literal["complete", "warnings", "failed"]
FailureKind = Literal[
    "encrypted",
    "ocr_failed",
    "unsupported",
    "extraction_failed",
]
PageQuality = Literal["good", "degraded", "ocr"]
MINIMUM_PAGE_TEXT_CHARS = 10
STANDALONE_IMAGE_SUFFIXES = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp"}
)
VISION_CAPABILITIES = frozenset({"image", "multimodal", "vision"})


class ExtractedPage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    number: int = Field(gt=0)
    ordinal: int = Field(ge=0)
    text: str
    markdown: str
    headings: tuple[str, ...] = ()
    quality: PageQuality = "good"
    text_chars: int = Field(default=0, ge=0)
    image_area: float = Field(default=0, ge=0, le=1)
    table_area: float = Field(default=0, ge=0, le=1)
    tables: int = Field(default=0, ge=0)
    table_structure_valid: bool = True

    @property
    def vision_candidate(self) -> VisionCandidate:
        return classify_page(
            page_number=self.number,
            text_chars=self.text_chars,
            image_area=self.image_area,
            table_area=self.table_area,
            tables=self.tables,
            table_structure_valid=self.table_structure_valid,
            low_quality_text=self.quality in {"degraded", "ocr"},
        )


class ExtractedDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    file_path: str = Field(min_length=1)
    file_hash: str = Field(min_length=1)
    parser: str = "docling"
    parser_version: str
    status: ConversionStatus
    pages: tuple[ExtractedPage, ...] = ()
    full_markdown: str = ""
    used_ocr: bool = False
    diagnostics: tuple[ExtractionDiagnostic, ...] = ()
    failure: FailureKind | None = None

    @property
    def page_count(self) -> int:
        return len(self.pages)

    def classify_visual_augmentation(
        self,
        embedding_profile: object,
    ) -> VisualAugmentationResult:
        return select_vision_candidates(
            (page.vision_candidate for page in self.pages),
            embedding_profile=embedding_profile,
        )


ConverterFactory = Callable[[bool], Any]


def _file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _default_converter(use_ocr: bool) -> DocumentConverter:
    accelerator_options = AcceleratorOptions(
        num_threads=6,
        device=AcceleratorDevice.AUTO,
    )
    pipeline_options = PdfPipelineOptions(
        do_ocr=use_ocr,
        do_table_structure=True,
        accelerator_options=accelerator_options,
    )
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options,
            )
        }
    )


def _status_value(result: Any) -> str:
    status = getattr(result, "status", "")
    value = getattr(status, "value", status)
    return str(value)


def _error_messages(result: Any) -> tuple[str, ...]:
    return tuple(
        str(message)
        for item in getattr(result, "errors", ())
        if (message := getattr(item, "error_message", None))
    )


def _parser_version() -> str:
    try:
        return version("docling-slim")
    except Exception:
        try:
            return version("docling")
        except Exception:
            return "unknown"


def _pypdfium_version() -> str:
    try:
        return version("pypdfium2")
    except Exception:
        return "unknown"


def _extract_pdf_with_pypdfium2(
    path: Path,
    file_hash: str,
) -> ExtractedDocument:
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        return _conversion_failure(
            path,
            file_hash,
            (f"The pypdfium2 package is required to parse PDF files: {exc}",),
        )

    try:
        pdf = pdfium.PdfDocument(str(path))
    except (OSError, ValueError, RuntimeError) as exc:
        return _conversion_failure(path, file_hash, (str(exc),))

    pages: list[ExtractedPage] = []
    try:
        for ordinal in range(len(pdf)):
            page = pdf[ordinal]
            text_page = page.get_textpage()
            try:
                markdown = str(text_page.get_text_range() or "").strip()
            finally:
                text_page.close()
                page.close()
            text_chars = useful_text_length(markdown)
            pages.append(
                ExtractedPage(
                    number=ordinal + 1,
                    ordinal=ordinal,
                    text=markdown,
                    markdown=markdown,
                    headings=extract_headings(markdown),
                    quality=(
                        "good"
                        if text_chars >= MINIMUM_PAGE_TEXT_CHARS
                        else "degraded"
                    ),
                    text_chars=text_chars,
                )
            )
    except (OSError, ValueError, RuntimeError) as exc:
        return _conversion_failure(path, file_hash, (str(exc),))
    finally:
        pdf.close()

    full_markdown = "\n\n".join(page.markdown for page in pages if page.markdown)
    diagnostics: tuple[ExtractionDiagnostic, ...] = ()
    if any(page.quality == "degraded" for page in pages):
        diagnostics = (
            ExtractionDiagnostic(
                code="low_text_quality",
                message="One or more PDF pages contained little extractable text.",
            ),
        )
    return ExtractedDocument(
        file_path=str(path),
        file_hash=file_hash,
        parser="pypdfium2",
        parser_version=_pypdfium_version(),
        status="warnings" if diagnostics else "complete",
        pages=tuple(pages),
        full_markdown=full_markdown,
        diagnostics=diagnostics,
    )


def _conversion_failure(
    path: Path,
    file_hash: str,
    messages: tuple[str, ...],
) -> ExtractedDocument:
    classified_failure = classify_failure(messages)
    if classified_failure == "encrypted":
        failure: FailureKind = "encrypted"
    elif classified_failure == "ocr_failed":
        failure = "ocr_failed"
    elif classified_failure == "unsupported":
        failure = "unsupported"
    else:
        failure = "extraction_failed"
    diagnostics = diagnostics_from_errors(messages, severity="error") or (
        ExtractionDiagnostic(
            code=failure,
            message="Docling conversion did not produce a document.",
            severity="error",
        ),
    )
    return ExtractedDocument(
        file_path=str(path),
        file_hash=file_hash,
        parser_version=_parser_version(),
        status="failed",
        diagnostics=diagnostics,
        failure=failure,
    )


def _page_numbers(document: Any) -> list[int]:
    pages = getattr(document, "pages", {})
    if hasattr(pages, "keys"):
        return sorted(int(number) for number in pages.keys())
    return []


def _page_item(document: Any, page_number: int) -> Any:
    pages = getattr(document, "pages", {})
    if not hasattr(pages, "get"):
        return None
    return pages.get(page_number) or pages.get(str(page_number))


def _items_for_page(
    document: Any,
    collection_name: str,
    page_number: int,
) -> tuple[Any, ...]:
    items = getattr(document, collection_name, ())
    if not isinstance(items, (list, tuple)):
        return ()
    return tuple(
        item
        for item in items
        if any(
            getattr(provenance, "page_no", None) == page_number
            for provenance in (getattr(item, "prov", ()) or ())
        )
    )


def _box_area(box: Any) -> float:
    width = getattr(box, "width", None)
    height = getattr(box, "height", None)
    if width is not None and height is not None:
        return max(0.0, float(width)) * max(0.0, float(height))
    try:
        left = float(getattr(box, "l"))
        right = float(getattr(box, "r"))
        top = float(getattr(box, "t"))
        bottom = float(getattr(box, "b"))
    except (AttributeError, TypeError, ValueError):
        return 0.0
    return max(0.0, right - left) * max(0.0, abs(top - bottom))


def _page_area(document: Any, page_number: int) -> float:
    page = _page_item(document, page_number)
    size = getattr(page, "size", None)
    if size is None:
        return 0.0
    try:
        return max(0.0, float(size.width)) * max(0.0, float(size.height))
    except (AttributeError, TypeError, ValueError):
        return 0.0


def _items_area(
    items: tuple[Any, ...],
    *,
    page_number: int,
) -> float:
    area = 0.0
    for item in items:
        for provenance in getattr(item, "prov", ()) or ():
            if getattr(provenance, "page_no", None) == page_number:
                area += _box_area(getattr(provenance, "bbox", None))
    return area


def _coverage_ratio(
    document: Any,
    *,
    page_number: int,
    items: tuple[Any, ...],
) -> float:
    page_area = _page_area(document, page_number)
    if page_area <= 0:
        return 0.0
    return min(1.0, _items_area(items, page_number=page_number) / page_area)


def _has_table_structure(markdown: str) -> bool:
    if "<table" in markdown.casefold():
        return True
    lines = [line.strip() for line in markdown.splitlines() if line.strip()]
    for index, line in enumerate(lines[:-1]):
        separator = lines[index + 1]
        if "|" in line and "|" in separator and all(
            character in "|-: " for character in separator
        ):
            return True
    return False


def _page_layout_metrics(
    document: Any,
    *,
    page_number: int,
    markdown: str,
) -> tuple[float, float, int, bool]:
    tables = _items_for_page(document, "tables", page_number)
    pictures = _items_for_page(document, "pictures", page_number)
    if not pictures:
        pictures = _items_for_page(document, "images", page_number)
    return (
        _coverage_ratio(document, page_number=page_number, items=pictures),
        _coverage_ratio(document, page_number=page_number, items=tables),
        len(tables),
        not tables or _has_table_structure(markdown),
    )


def _extract_pages(document: Any, *, used_ocr: bool) -> tuple[ExtractedPage, ...]:
    numbers = _page_numbers(document)
    if not numbers:
        markdown = str(document.export_to_markdown() or "")
        image_area, table_area, tables, table_structure_valid = (
            _page_layout_metrics(
                document,
                page_number=1,
                markdown=markdown,
            )
        )
        return (
            ExtractedPage(
                number=1,
                ordinal=0,
                text=markdown,
                markdown=markdown,
                headings=extract_headings(markdown),
                text_chars=useful_text_length(markdown),
                image_area=image_area,
                table_area=table_area,
                tables=tables,
                table_structure_valid=table_structure_valid,
                quality=(
                    "ocr"
                    if used_ocr
                    else (
                        "good"
                        if useful_text_length(markdown) >= MINIMUM_PAGE_TEXT_CHARS
                        else "degraded"
                    )
                ),
            ),
        )
    pages: list[ExtractedPage] = []
    for ordinal, number in enumerate(numbers):
        markdown = str(document.export_to_markdown(page_no=number) or "")
        quality: PageQuality = "ocr" if used_ocr else "good"
        if useful_text_length(markdown) < MINIMUM_PAGE_TEXT_CHARS:
            quality = "degraded" if not used_ocr else "ocr"
        image_area, table_area, tables, table_structure_valid = (
            _page_layout_metrics(
                document,
                page_number=number,
                markdown=markdown,
            )
        )
        pages.append(
            ExtractedPage(
                number=number,
                ordinal=ordinal,
                text=markdown,
                markdown=markdown,
                headings=extract_headings(markdown),
                quality=quality,
                text_chars=useful_text_length(markdown),
                image_area=image_area,
                table_area=table_area,
                tables=tables,
                table_structure_valid=table_structure_valid,
            )
        )
    return tuple(pages)


def _from_result(
    path: Path,
    file_hash: str,
    result: Any,
    *,
    used_ocr: bool,
) -> ExtractedDocument:
    status_value = _status_value(result)
    errors = _error_messages(result)
    if status_value not in {"success", "partial_success"}:
        return _conversion_failure(path, file_hash, errors)

    pages = _extract_pages(getattr(result, "document"), used_ocr=used_ocr)
    full_markdown = "\n\n".join(page.markdown for page in pages if page.markdown)
    if used_ocr and not useful_text_length(full_markdown):
        return _conversion_failure(
            path,
            file_hash,
            ("OCR failed to recover usable document text.",),
        )
    diagnostics = diagnostics_from_errors(errors)
    if any(page.quality == "degraded" for page in pages):
        diagnostics += (
            ExtractionDiagnostic(
                code="low_text_quality",
                message="One or more pages contained little extractable text.",
            ),
        )

    return ExtractedDocument(
        file_path=str(path),
        file_hash=file_hash,
        parser_version=_parser_version(),
        status="warnings" if diagnostics else "complete",
        pages=pages,
        full_markdown=full_markdown,
        used_ocr=used_ocr,
        diagnostics=diagnostics,
    )


class DoclingAdapter:
    def __init__(
        self,
        converter_factory: ConverterFactory | None = None,
        *,
        vision_gateway: Any | None = None,
        vision_profile: object | None = None,
        allow_gemini_vision: bool = False,
    ) -> None:
        self.converter_factory = converter_factory or _default_converter
        self.vision_gateway = vision_gateway
        self.vision_profile = vision_profile
        self.allow_gemini_vision = allow_gemini_vision

    def confirm_gemini_vision(self) -> None:
        self.allow_gemini_vision = True

    def extract(self, file_path: str | Path) -> ExtractedDocument:
        path = Path(file_path).expanduser().resolve()
        file_hash = _file_hash(path)
        if path.suffix.casefold() in STANDALONE_IMAGE_SUFFIXES:
            return self._extract_standalone_image(path, file_hash)
        try:
            result = self.converter_factory(False).convert(
                path,
                raises_on_error=False,
            )
        except (ConversionError, OSError, ValueError, ImportError) as exc:
            if path.suffix.casefold() == ".pdf":
                return _extract_pdf_with_pypdfium2(path, file_hash)
            return _conversion_failure(path, file_hash, (str(exc),))

        document = _from_result(path, file_hash, result, used_ocr=False)
        if (
            path.suffix.casefold() == ".pdf"
            and (
                document.status == "failed"
                or useful_text_length(document.full_markdown) < MINIMUM_PAGE_TEXT_CHARS
            )
            and document.failure not in {"encrypted", "unsupported"}
        ):
            fallback = _extract_pdf_with_pypdfium2(path, file_hash)
            if (
                fallback.status != "failed"
                and useful_text_length(fallback.full_markdown) >= MINIMUM_PAGE_TEXT_CHARS
            ):
                return fallback
        if (
            path.suffix.casefold() == ".pdf"
            and document.status != "failed"
            and useful_text_length(document.full_markdown) < MINIMUM_PAGE_TEXT_CHARS
        ):
            try:
                result = self.converter_factory(True).convert(
                    path,
                    raises_on_error=False,
                )
            except (ConversionError, OSError, ValueError, ImportError):
                return _extract_pdf_with_pypdfium2(path, file_hash)
            document = _from_result(path, file_hash, result, used_ocr=True)
        return document

    @staticmethod
    def _vision_profile_supports_images(profile: object | None) -> bool:
        if profile is None:
            return False
        model = getattr(profile, "model", None)
        if not isinstance(model, str) or not model.strip():
            return False
        capabilities = getattr(profile, "capabilities", ())
        if not isinstance(capabilities, (list, tuple, set, frozenset)):
            return False
        return any(
            isinstance(capability, str)
            and capability.strip().casefold() in VISION_CAPABILITIES
            for capability in capabilities
        )

    @staticmethod
    def _resolve_vision_description(awaitable: Any) -> str:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            async def resolve() -> str:
                return str(await awaitable)

            return asyncio.run(resolve())
        raise RuntimeError(
            "Vision description cannot be requested inside an active asyncio loop."
        )

    def _extract_standalone_image(
        self,
        path: Path,
        file_hash: str,
    ) -> ExtractedDocument:
        mime_type, _ = mimetypes.guess_type(str(path), strict=False)
        mime_type = mime_type or "application/octet-stream"
        stat = path.stat()
        profile_supported = self._vision_profile_supports_images(
            self.vision_profile
        )

        gemini_vision = (
            getattr(self.vision_gateway, "provider", None) == "gemini"
        )
        vision_allowed = (
            not gemini_vision
            or self.allow_gemini_vision
        )
        if (
            profile_supported
            and self.vision_gateway is not None
            and vision_allowed
        ):
            model = getattr(self.vision_profile, "model")
            try:
                image_bytes = path.read_bytes()
                result = self.vision_gateway.chat(
                    model,
                    messages=(
                        {
                            "role": "system",
                            "content": (
                                "Describe the supplied image as searchable document text. "
                                "Report visible text, subjects, objects, layout, and "
                                "other factual details. Do not guess hidden context."
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"Describe {path.name}.",
                            "images": (image_bytes,),
                            "image_mime_type": mime_type,
                        },
                    ),
                )
                if hasattr(result, "__await__"):
                    result = self._resolve_vision_description(result)
                description = str(result).strip()
            except Exception as exc:
                description = ""
                vision_error = str(exc).strip()
            else:
                vision_error = ""

            if description:
                markdown = (
                    f"# {path.name}\n\n"
                    f"{description}\n\n"
                    f"Image type: {mime_type}\n"
                    f"Size: {stat.st_size} bytes"
                )
                text_chars = useful_text_length(markdown)
                page = ExtractedPage(
                    number=1,
                    ordinal=0,
                    text=description,
                    markdown=markdown,
                    headings=(path.name,),
                    quality="good",
                    text_chars=text_chars,
                    image_area=1.0,
                )
                return ExtractedDocument(
                    file_path=str(path),
                    file_hash=file_hash,
                    parser="vision",
                    parser_version=_parser_version(),
                    status="complete",
                    pages=(page,),
                    full_markdown=markdown,
                )
        else:
            if gemini_vision and not vision_allowed:
                vision_error = (
                    "Gemini vision description is awaiting cost approval."
                )
            else:
                vision_error = "No vision-capable generation model is available."

        markdown = (
            f"# {path.name}\n\n"
            f"Image type: {mime_type}\n"
            f"Size: {stat.st_size} bytes"
        )
        diagnostic_message = vision_error or (
            "The image could not be described by the configured vision model."
        )
        page = ExtractedPage(
            number=1,
            ordinal=0,
            text=markdown,
            markdown=markdown,
            headings=(path.name,),
            quality="degraded",
            text_chars=useful_text_length(markdown),
            image_area=1.0,
        )
        return ExtractedDocument(
            file_path=str(path),
            file_hash=file_hash,
            parser="metadata",
            parser_version=_parser_version(),
            status="warnings",
            pages=(page,),
            full_markdown=markdown,
            diagnostics=(
                ExtractionDiagnostic(
                    code="vision_description_unavailable",
                    message=diagnostic_message,
                ),
            ),
        )


def extract_document(
    file_path: str | Path,
    *,
    converter_factory: ConverterFactory | None = None,
    vision_gateway: Any | None = None,
    vision_profile: object | None = None,
    allow_gemini_vision: bool = False,
) -> ExtractedDocument:
    return DoclingAdapter(
        converter_factory,
        vision_gateway=vision_gateway,
        vision_profile=vision_profile,
        allow_gemini_vision=allow_gemini_vision,
    ).extract(file_path)
