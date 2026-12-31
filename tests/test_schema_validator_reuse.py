"""
Pydantic reuses the compiled validator of a nested schema instead of compiling the
schema again for every model that contains it (#1444). The root validator of a reused
schema runs twice for the same object, which must not be noticeable.
"""

from typing import Optional, Union

import pytest
from pydantic import ConfigDict, ValidationError, model_validator

from ninja import Schema
from ninja.schema import DjangoGetter, pydantic_version

calls = []


@pytest.fixture(autouse=True)
def clear_calls():
    calls.clear()


class Tag(Schema):
    name: str


class Book(Schema):
    tag: Tag
    more_tags: list[Tag] = []
    label: str = ""

    @staticmethod
    def resolve_label(obj, context):
        calls.append((obj, context))
        return obj["tag"]["name"].upper()


class Shelf(Schema):
    books: list[Book]


def reuses(schema):
    return "Prebuilt" in repr(schema.__pydantic_validator__)


@pytest.mark.skipif(
    pydantic_version < [2, 11], reason="pydantic does not reuse validators"
)
def test_validator_of_nested_schema_is_reused():
    assert reuses(Shelf)
    # Tag contains no other schema: compiled again, which saves the second run
    assert not reuses(Book)


def test_schema_with_one_nested_schema_is_compiled_again():
    class Note(Schema):
        tag: Tag

    class Notes(Schema):
        notes: list[Note]

    assert not reuses(Notes)


def test_resolver_runs_once_with_the_original_object():
    books = [{"tag": {"name": "a"}}, {"tag": {"name": "b"}}]
    context = {"key": "value"}

    shelf = Shelf.model_validate({"books": books}, context=context)

    assert [book.label for book in shelf.books] == ["A", "B"]
    assert calls == [(books[0], context), (books[1], context)]


def test_resolver_of_recursive_schema_gets_the_original_object():
    class Node(Schema):
        name: str
        label: str = ""
        children: list["Node"] = []

        @staticmethod
        def resolve_label(obj):
            return obj["name"].upper()

    class Tree(Schema):
        root: Node

    tree = Tree.model_validate({"root": {"name": "a", "children": [{"name": "b"}]}})

    assert tree.root.label == "A"
    assert tree.root.children[0].label == "B"


def test_getter_with_another_context_is_not_taken_for_a_second_run():
    class Note(Schema):
        text: str

        @staticmethod
        def resolve_text(obj, context):
            return context

    getter = DjangoGetter({}, Note, "old")

    assert Note.model_validate(getter, context="new").text == "new"


@pytest.mark.parametrize("mode", ["before", "after", "wrap"])
def test_own_model_validator_runs_once(mode):
    def before(cls, values):
        calls.append(mode)
        return values

    def after(self):
        calls.append(mode)
        return self

    def wrap(cls, values, handler):
        calls.append(mode)
        return handler(values)

    function = {
        "before": classmethod(before),
        "after": after,
        "wrap": classmethod(wrap),
    }

    class Child(Schema):
        tag: Tag
        other: Tag
        check = model_validator(mode=mode)(function[mode])

    class Parent(Schema):
        child: Child

    Parent.model_validate({"child": {"tag": {"name": "a"}, "other": {"name": "b"}}})

    assert calls == [mode]


def test_own_root_validator_runs_once():
    class Child(Schema):
        tag: Tag
        other: Tag

        @model_validator(mode="wrap")
        @classmethod
        def _run_root_validator(cls, values, handler, info):
            calls.append(values)
            return handler(values)

    class Parent(Schema):
        child: Child

    child = {"tag": {"name": "a"}, "other": {"name": "b"}}
    Parent.model_validate({"child": child})

    assert calls == [child]


@pytest.mark.parametrize(
    "config", [ConfigDict(extra="forbid"), ConfigDict(validate_assignment=True)]
)
def test_schema_that_validates_its_input_first_is_not_reused(config):
    class Child(Schema):
        model_config = config
        tag: Tag
        other: Tag

    class Parent(Schema):
        child: Child

    assert not reuses(Parent)


def test_error_location_in_a_union():
    class Child(Schema):
        value: Union[Book, Tag]
        other: Optional[Book] = None

    with pytest.raises(ValidationError) as error:
        Child.model_validate({"value": {}, "other": {"tag": {}}})

    assert {e["loc"] for e in error.value.errors()} >= {
        ("value", "function-wrap[_run_root_validator()]", "tag"),
        ("value", "function-wrap[_run_root_validator()]", "name"),
        ("other", "tag", "name"),
    }
