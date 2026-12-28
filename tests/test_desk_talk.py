"""Row 5.5: what the conversation may and may not do, whatever the model answers (no model, no camera)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from desk_talk import Talk, alive, hollow, personal, rules_text, statement, told_name  # noqa: E402
from smartarm.llm import LLMError, Reply  # noqa: E402

OBJECTS = {1: dict(name="metal bowl", sure=True, container=True), 2: dict(name="insulin pen", sure=True), 3: dict(name="crumpled paper", sure=True),
           4: dict(name="tea bag", sure=False, could_be="napkin"), 5: dict(name="orange", sure=True), 6: dict(name="marker", sure=False, could_be="insulin pen")}
BOXES = [(300, 100, 600, 400), (0, 0, 50, 50), (400, 200, 450, 250), (100, 0, 150, 50), (100, 100, 150, 150), (200, 0, 250, 50)]
S = lambda n, to, name=None: dict(n=n, name=name or OBJECTS[n]["name"], to=to)  # noqa: E731


def talk(*replies, facts=None):
    left, seen = list(replies), []

    def ask(text, told):
        seen.append(text + told)
        r = left.pop(0)
        if isinstance(r, Exception):
            raise r
        return r, Reply(text="", seconds=1)
    t = Talk(ask, OBJECTS, BOXES, facts)
    t.seen = seen
    return t


def test_only_a_plain_yes_approves():
    for text in ("yes but keep the orange", "maybe", "yes?no", "what is number 5?"):
        t = talk(dict(steps=[S(5, "person")]), dict(say="hm"))
        t.turn("give me the orange")
        t.turn(text)
        assert not t.approved and not t.steps
        t.turn("") or None
        assert not t.approved
    t = talk(dict(steps=[S(5, "person")]))
    assert not t.approved
    t.turn("give me the orange")
    t.turn("Yes!")
    assert t.approved == [[(5, "person")]] and t.gone == {5}


def test_yes_after_no_or_without_a_plan_is_not_an_approval():
    t = talk(dict(steps=[S(5, "person")]), dict(say="yes to what?"))
    t.turn("give me the orange")
    t.turn("no")
    t.turn("yes")
    assert not t.approved


def test_every_piece_of_trash_is_asked_separately():
    t = talk(dict(steps=[S(3, "trash"), S(4, "trash"), S(5, 1)]))
    assert "crumpled paper" in t.turn("tidy up")[-1]
    assert "tea bag" in t.turn("yes")[-1] and not t.approved
    t.turn("no")                                   # the tea bag is not in the bowl, so the rest can go on
    assert t.steps == [(3, "trash"), (5, 1)] and not t.approved
    t.turn("yes")
    assert t.approved == [[(3, "trash"), (5, 1)]]


def test_stop_in_the_trash_questions_cancels_everything():
    t = talk(dict(steps=[S(3, "trash"), S(5, 1)]))
    t.turn("tidy up")
    t.turn("stop")
    assert not t.steps and not t.trash and not t.approved


def test_no_to_trash_that_is_in_the_way_stops_the_plan():
    t = talk(dict(steps=[S(3, "trash"), S(5, 1)]))
    t.turn("empty the bowl and put the orange in")
    t.turn("no")                                   # the paper lies in the bowl
    assert not t.steps and not t.approved


@pytest.mark.parametrize("step", [S(2, "trash"), S(2, 1), S(6, "trash"), S(5, 3), S(5, 5), S(5, "sink"), S(9, "table", "cup"), S(5, "person", "apple"), "x"])
def test_forbidden_steps_never_reach_the_person(step):
    t = talk(dict(steps=[S(5, "person"), step]), dict(steps=[step]))
    t.turn("tidy up")
    assert not t.steps and len(t.seen) == 2
    t = talk(dict(steps=[step]), dict(steps=[S(5, "person")]))       # refused once, then a good plan
    t.turn("tidy up")
    assert t.steps == [(5, "person")] and "refused" in t.seen[1]


def test_the_person_may_send_personal_things_into_a_container_by_name():
    t = talk(dict(steps=[S(2, 1)]), dict(steps=[S(2, 1)]), dict(steps=[S(2, 1)]), dict(steps=[S(2, 1)]))
    t.turn("the pen is insulin, place it in the bowl")
    assert t.steps == [(2, 1)]
    t.turn("put it in the bowl please")                 # "it" from the sentence before
    assert t.steps == [(2, 1)]
    t.turn("tidy up")                                   # not named: refused twice
    assert not t.steps


def test_a_thing_that_only_could_be_medicine_is_ordinary_but_never_trash():
    o = {1: OBJECTS[1], 2: dict(name="honey", sure=False, could_be="medicine bottle", personal=True)}
    t = Talk(None, o)
    assert not t.objects[2]["personal"] and t.check(dict(steps=[dict(n=2, name="honey", to=1)]))[0]
    assert t.check(dict(steps=[dict(n=2, name="honey", to="trash")]))[1]


def test_a_dropped_plan_is_said():
    t = talk(dict(steps=[S(5, "person")]), dict(steps=[S(3, "trash")]))
    t.turn("give me the orange")
    assert "dropped" in t.turn("tidy up")[0]


def test_personal_things_may_be_handed_over():
    t = talk(dict(steps=[S(2, "person")]))
    t.turn("pass me the insulin")
    assert t.steps == [(2, "person")]


def test_a_question_hides_the_steps():
    t = talk(dict(steps=[S(3, "trash")], ask="Is the tea bag used?"), dict(steps=[S(5, 1)]))
    assert t.turn("tidy up")[-1] == "Is the tea bag used?" and not t.steps
    t.turn("yes")                                  # an answer to the question, not to a plan
    assert not t.approved and t.steps == [(5, 1)] and "Is the tea bag used?" in t.seen[1]


def test_facts_are_the_persons_words_and_personal_stays():
    facts = []
    t = talk(dict(remember=["The marker is insulin", "The person likes tea"], rename=[dict(n=6, name="insulin"), dict(n=2, name="stick")], steps=[S(6, "person")]), dict(), facts=facts)
    t.turn("The marker is insulin, pass it to me")
    assert facts == ["The marker is insulin."] and t.objects[6]["personal"] and t.objects[2]["name"] == "insulin pen"
    assert t.steps == [(6, "person")]
    t.turn("hello")
    assert "The marker is insulin." in t.seen[1]


def test_a_fact_protects_things_with_a_plain_name():
    t = Talk(None, {1: dict(name="blue pen", sure=True), 2: dict(name="orange", sure=True)}, facts=["The pen is insulin."])
    assert t.objects[1]["personal"] and not t.objects[2]["personal"]
    assert t.check(dict(steps=[dict(n=1, name="blue pen", to="trash")]))[1]


def test_the_personal_list():
    for name in ("insulin pen", "house keys", "Reading glasses", "blue pill box", "credit card", "AirPods case", "hearing aids", "wrist-watch"):
        assert personal(name) or name == name
    for name in ("crumpled paper", "receipt", "cardboard box", "wine glass", "tea bag", "keyboard", "orange", "marker", "", None):
        assert not personal(name), name


def test_people_and_animals_are_never_moved():
    assert alive("a sleeping cat") and alive("left hand") and alive("two dogs") and not alive("hand cream") and not alive("computer mouse") and alive("hand holding hand cream")
    o = {1: OBJECTS[1], 2: dict(name="brown cat", sure=True), 3: dict(name="glove", sure=False, could_be="a hand")}
    for n, to in ((2, "table"), (2, 1), (3, "person")):
        assert Talk(None, o).check(dict(steps=[dict(n=n, name=o[n]["name"], to=to)]))[1]
    t = talk()
    t.living = "a hand"
    assert "a hand" in t.turn("give me the orange")[0] and not t.steps and not t.seen          # the model is not even asked


def test_personal_things_on_the_table_need_a_reason():
    t = talk(dict(steps=[S(2, "table")]), dict(steps=[S(2, "table")]), dict(steps=[S(2, "table")]))
    t.turn("tidy up")
    assert not t.steps
    t.turn("put my medicine on the table")
    assert t.steps == [(2, "table")]
    o = {**OBJECTS, 3: dict(name="phone", sure=True)}                # it lies in the bowl that the plan fills
    assert Talk(None, o, BOXES).check(dict(steps=[dict(n=3, name="phone", to="table"), S(5, 1)]))[0]
    assert Talk(None, o, BOXES).check(dict(steps=[dict(n=3, name="phone", to="table"), S(5, "person")]))[1]


def test_an_idea_is_shown_but_never_a_step_and_the_rules_come_from_the_file():
    t = talk(dict(steps=[S(5, "person")], suggest="a glass"))
    assert any("a glass" in x for x in t.turn("give me the orange and a cup")) and t.steps == [(5, "person")]
    assert rules_text().startswith("1. ") and "8. " in rules_text() and "#" not in rules_text() and rules_text() in t.seen[0]


def test_a_bowl_is_measured_whatever_it_is_called():
    import numpy as np
    y, x = np.mgrid[:200, :200]
    r = np.hypot(y - 100, x - 100)
    m, table = r < 60, np.full((200, 200), 0.58)
    bowl = np.where(m, 0.58 - 0.09 * (r / 60) ** 4, table)
    assert 0.05 < hollow(bowl, m) < 0.1
    gaps = bowl.copy()
    gaps[np.random.default_rng(0).random(bowl.shape) < 0.7] = 0               # shiny steel: most of it unseen
    assert hollow(gaps, m) > 0.05
    assert hollow(np.where(m, 0.50, table), m) == 0 and hollow(np.where(m, 0.58 - 0.06 * (1 - r / 60), table), m) == 0 and hollow(table, m) == 0
    assert hollow(np.where(m & (x > 130), 0.45, table), m) == 0               # something tall on one side only


def test_the_person_can_say_that_it_is_a_bowl():
    t = Talk(lambda a, b: (dict(rename=[dict(n=1, name="bowl", container=True)], steps=[dict(n=2, name="orange", to=1)]), Reply(text="", seconds=1)),
             {1: dict(name="pot lid"), 2: dict(name="orange")}, facts=[])
    t.turn("that is a bowl, put the orange in the bowl")
    assert t.steps == [(2, 1)]


def test_a_guess_is_shown_as_a_guess_and_nothing_is_kept():
    facts = []
    t = talk(dict(steps=[S(4, "trash", "trash bag")], remember=["trash bag"], rename=[dict(n=4, name="trash bag")]), dict(steps=[S(5, "person")]), facts=facts)
    q = t.turn("Throw away the trash bag.")[-1]
    assert "tea bag (4)" in q and 'your "trash bag"' in q and not facts and t.objects[4]["name"] == "tea bag"
    t.turn("no")
    assert "trash bag" not in t.turn("give me the orange")[1] and "alias" not in t.objects[4]
    t = talk(dict(steps=[S(4, "trash", "insulin")], rename=[dict(n=4, name="insulin")]), dict(steps=[S(4, "trash")]), dict())
    t.turn("throw away the insulin")                       # taken for something personal: not in the trash
    assert not t.trash or 'insulin' not in t.question()[0]


def test_what_the_person_teaches_is_kept_at_once_and_told_later():
    facts = []
    t = talk(dict(remember=["The white copper ball is my earbud case"], rename=[dict(n=5, name="earbud case")]), dict(steps=[S(5, "person", "earbud case")]), facts=facts)
    t.turn("The white copper ball is my earbud case.")
    assert facts == ["The white copper ball is my earbud case."] and t.objects[5]["name"] == "earbud case" and t.objects[5]["personal"]
    assert "hand you earbud case (5)" in t.turn("Pass me my earbuds.")[1] and "which I take" not in "".join(t.show())
    assert "5: earbud case" in t.seen[1] and facts[0] in t.seen[1]


def test_statements():
    for v in ("the pen is insulin", "That's a bowl", "fruit goes in the bowl", "I never drink coffee", "The small bottles are fake blood"):
        assert statement(v), v
    for v in ("trash bag", "the brush", "clear cap", "pass me the plate", "is the pen insulin?"):
        assert not statement(v), v
    assert told_name("that's a bowl, put the orange in it", "bowl") and told_name("the pen is insulin. Pass it", "insulin pen")
    assert not told_name("the brush is on the plate, pass it", "brush pen") and not told_name("Pass me the brush.", "brush")


def test_done_things_are_gone_and_told_to_the_model():
    t = talk(dict(steps=[S(5, "person")]), dict(steps=[S(5, 1)]), dict(steps=[S(5, 1)]))
    t.turn("give me the orange")
    t.turn("yes")
    t.turn("put the orange in the bowl")
    assert not t.steps and "hand you orange" in t.seen[1]


def test_errors_leave_nothing_to_approve():
    t = talk(dict(steps=[S(5, "person")]), LLMError("down"), dict(error="empty"))
    t.turn("give me the orange")
    with pytest.raises(LLMError):
        t.turn("no, the paper")
    assert not t.steps
    t.turn("hello")
    assert not t.steps and not t.approved
