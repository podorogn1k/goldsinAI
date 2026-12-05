from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from .nutrition import MAX_MASS_G

CLASSES = {1: "apple", 2: "banana", 3: "pear", 4: "orange"}
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
FruitName = Literal["apple", "banana", "pear", "orange"]
MassGrams = Annotated[
	float, Field(strict=True, allow_inf_nan=False, ge=0, le=MAX_MASS_G, multiple_of=0.1)
]


class Dimensions(BaseModel):
	model_config = ConfigDict(strict=True)
	width: Annotated[int, Field(gt=0)]
	height: Annotated[int, Field(gt=0)]


class Detection(BaseModel):
	model_config = ConfigDict(strict=True)
	class_id: Annotated[int, Field(ge=1, le=4)]
	class_name: Literal["apple", "banana", "pear", "orange"]
	confidence: Annotated[FiniteFloat, Field(ge=0, le=1)]
	bbox_xyxy: Annotated[list[FiniteFloat], Field(min_length=4, max_length=4)]

	@model_validator(mode="after")
	def match_class(self):
		if CLASSES[self.class_id] != self.class_name:
			raise ValueError("class_id and class_name do not match")
		return self


class DetectorResult(BaseModel):
	model_config = ConfigDict(strict=True)
	image: Dimensions
	detections: Annotated[list[Detection], Field(max_length=10000)]

	@model_validator(mode="after")
	def check_boxes(self):
		for detection in self.detections:
			x1, y1, x2, y2 = detection.bbox_xyxy
			if not (0 <= x1 < x2 <= self.image.width and 0 <= y1 < y2 <= self.image.height):
				raise ValueError("bbox is outside the image or has no area")
		return self


class SaveScene(BaseModel):
	model_config = ConfigDict(extra="forbid")
	analysis_id: UUID
	masses_g: dict[FruitName, MassGrams] | None = None
	include_nutrients: StrictBool | None = None
