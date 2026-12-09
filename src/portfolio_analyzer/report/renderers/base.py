"""The skeleton every output format shares.

A renderer implements one hook per block type; :meth:`Renderer.render` walks
the document in order and calls them. Section and document boundaries have
hooks too, doing nothing by default.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from portfolio_analyzer.report.model import (
    Block,
    Bullets,
    Callout,
    Chart,
    Document,
    Heading,
    Paragraph,
    Preformatted,
    Section,
    Table,
)

__all__ = ["Renderer"]


class Renderer(ABC):
    """Walks a document and calls the hook of each block."""

    def render(self, document: Document) -> None:
        self.begin(document)
        for section in document.sections:
            self.begin_section(section)
            for block in section.blocks:
                self._dispatch(block)
            self.end_section(section)
        self.end(document)

    def _dispatch(self, block: Block) -> None:
        match block:
            case Heading():
                self.heading(block)
            case Paragraph():
                self.paragraph(block)
            case Bullets():
                self.bullets(block)
            case Preformatted():
                self.preformatted(block)
            case Callout():
                self.callout(block)
            case Table():
                self.table(block)
            case Chart():
                self.chart(block)
            case _:  # pragma: no cover - the Block union is closed
                raise TypeError(f"unknown block: {type(block).__name__}")

    # ---------------------------------------------------------- boundaries
    def begin(self, document: Document) -> None:  # noqa: B027 - optional hook
        """Before the first section (cover, front matter)."""

    def end(self, document: Document) -> None:  # noqa: B027 - optional hook
        """After the last section (write the file)."""

    def begin_section(self, section: Section) -> None:  # noqa: B027 - optional hook
        """Before the blocks of ``section``."""

    def end_section(self, section: Section) -> None:  # noqa: B027 - optional hook
        """After the blocks of ``section``."""

    # -------------------------------------------------------------- blocks
    @abstractmethod
    def heading(self, block: Heading) -> None: ...

    @abstractmethod
    def paragraph(self, block: Paragraph) -> None: ...

    @abstractmethod
    def bullets(self, block: Bullets) -> None: ...

    @abstractmethod
    def preformatted(self, block: Preformatted) -> None: ...

    @abstractmethod
    def callout(self, block: Callout) -> None: ...

    @abstractmethod
    def table(self, block: Table) -> None: ...

    @abstractmethod
    def chart(self, block: Chart) -> None: ...
