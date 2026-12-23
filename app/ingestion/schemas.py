from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, PositiveInt, StringConstraints, model_validator

NonBlank = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]


class DocumentChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: NonBlank
    doc_id: NonBlank
    title: NonBlank
    section: NonBlank
    page_start: PositiveInt
    page_end: PositiveInt
    text: NonBlank

    @model_validator(mode="after")
    def validate_pages(self) -> Self:
        if self.page_end < self.page_start:
            raise ValueError("page_end must be at least page_start")
        return self


class GoldEvalItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: NonBlank
    expected_doc: NonBlank | None
    expected_page: PositiveInt | None
    supporting_quote: NonBlank | None
    answerable: bool

    @model_validator(mode="after")
    def validate_evidence(self) -> Self:
        evidence = (self.expected_doc, self.expected_page, self.supporting_quote)
        if self.answerable and None in evidence:
            raise ValueError("Answerable questions require a document, page and quote")
        if not self.answerable and any(value is not None for value in evidence):
            raise ValueError("Use null evidence fields for unanswerable questions")
        return self
