import gc
import weakref
from typing import Annotated, Any, Literal, Optional, Union

import pytest
from pydantic import Field

from ninja import Schema
from ninja.operation import Operation
from ninja.responses import codes_4xx


class Cat(Schema):
    kind: Literal["cat"]


class Dog(Schema):
    kind: Literal["dog"]


Pet = Annotated[Union[Cat, Dog], Field(discriminator="kind")]


def response_models(response: Any) -> dict:
    operation = Operation("/", ["GET"], lambda request: None, response=response)
    return operation.response_models


@pytest.mark.parametrize("response", [Cat, list[Cat], Optional[Cat], Pet, list[Pet]])
def test_operations_share_the_response_model(response):
    first, second = response_models(response), response_models(response)
    assert first[200] is second[200]


def test_status_codes_share_the_response_model():
    models = response_models({200: Dog, codes_4xx: Cat})
    assert len(set(models.values())) == 2


@pytest.mark.parametrize(
    "left, right",
    [
        # equal for python, but a different schema
        (Union[Cat, Dog], Union[Dog, Cat]),
        (list[Union[Cat, Dog]], list[Union[Dog, Cat]]),
        (Literal["a", "b"], Literal["b", "a"]),
        (Literal[1], Literal[True]),
        (Cat, list[Cat]),
    ],
)
def test_different_types_do_not_share(left, right):
    first, second = response_models(left), response_models(right)
    assert first[200] is not second[200]
    assert first[200].json_schema() != second[200].json_schema()


def test_unhashable_metadata():
    response = Annotated[int, {"not": "hashable"}]
    first, second = response_models(response), response_models(response)
    assert first[200] is not second[200]


def test_unused_response_model_is_released():
    class Temporary(Schema):
        id: int

    ref = weakref.ref(response_models(Temporary)[200])
    gc.collect()
    assert ref() is None
