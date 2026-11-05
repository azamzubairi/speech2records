"""Gradio driver for the turn protocol.

This module is a *driver*, not a stage. It renders `Turn`s and feeds utterances
back in; all of the logic lives in `s2r.state.Session`. Swapping this for a
tablet interface, a CLI or a test harness changes nothing behind it, which is the
point of the boundary described in `s2r.clarification.turns`.

The flow the speaker sees:

    record -> transcribe -> (which kind?) -> (questions?) -> ... -> confirm -> saved

Audio is written to the capture store before any model runs, so a failure
anywhere downstream costs a retry, not the recording. Every visible string comes
from `prompts/messages/<language>.yaml`.

One rule governs everything this driver renders: **a recording it cannot use
must not erase the conversation**. A silent microphone, an empty transcript or a
refused save all leave the session untouched, so the screen goes on showing the
outstanding question and what has been collected. Blanking the panels instead
tells the speaker their answers were lost, and they start the record again.
"""

from __future__ import annotations

import asyncio
import html
import logging
import threading
from collections.abc import Callable
from typing import Any

import gradio as gr

from s2r.asr import Transcriber
from s2r.capture import CaptureStore
from s2r.clarification import Turn
from s2r.config import Settings, load_settings
from s2r.llm import preload
from s2r.persistence import Database
from s2r.prompts import load_prompts
from s2r.render import describe, format_value, parse_value
from s2r.schema import RecordTypeDecl, is_blank, load_domain
from s2r.state import Session

log = logging.getLogger(__name__)

CSS = """
.records-wrap {
  max-height: 60vh; overflow-y: auto; border-radius: 6px;
  border: 1px solid var(--border-color-primary);
}
.records { width: 100%; border-collapse: collapse; font-size: 0.95em; }
.records th {
  position: sticky; top: 0; padding: 8px 10px; text-align: left;
  background: var(--background-fill-secondary);
  border-bottom: 2px solid var(--border-color-primary);
}
.records td {
  padding: 8px 10px; vertical-align: top;
  border-bottom: 1px solid var(--border-color-primary);
}
.records-empty { padding: 12px; opacity: 0.65; font-style: italic; }
"""

Screen = tuple[str, str, Any, str, Any, Any, Any]
"""What every event redraws: status, draft, record-type list, stored records,
and the correction panel with its field list and value box."""


class UIState:
    """Holds the long-lived objects. One per process, not per browser tab."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.domain = load_domain(settings.paths.schema_file)
        self.prompts = load_prompts(settings, self.domain)
        self.store = CaptureStore(settings.paths.data_dir)
        self.transcriber = Transcriber(settings, self.domain, self.prompts)
        self.database = Database(settings.database_path, self.domain)
        self.session = self._new_session()

    def _new_session(self) -> Session:
        return Session(self.settings, self.domain, self.prompts, database=self.database)

    def reset(self) -> Session:
        self.session = self._new_session()
        return self.session

    def text(self, key: str, **placeholders: Any) -> str:
        return self.prompts.message(key, **placeholders)


def _format_draft(
    state: UIState,
    values: dict[str, Any],
    items: list[dict[str, Any]],
    record_type: RecordTypeDecl | None = None,
) -> str:
    lines = [
        f"- **{label}**: {text}"
        for label, text in describe(
            values,
            items,
            item_label=lambda i: state.text("ui.item", index=i),
            record_type=record_type,
            yes_no=(state.text("value.affirmed"), state.text("value.denied")),
        )
    ]
    return "\n".join(lines) or state.text("ui.no_values")


def _records_html(state: UIState) -> str:
    rows: list[str] = []
    shown = state.settings.ui.records_shown
    for record_type in state.domain.record_types:
        # A reference is stored as the entry's row id; show its name instead.
        names = {
            decl.name: {e.id: e.name for e in state.database.entries(decl.references)}
            for decl in record_type.all_fields
            if decl.type == "reference" and decl.references is not None
        }
        for row in state.database.fetch_all(record_type)[:shown]:
            visible = {
                k: names[k].get(v, v) if k in names else v
                for k, v in row.items()
                if v is not None and not k.startswith("_")
            }
            cells = ", ".join(f"{k}={v}" for k, v in visible.items())
            rows.append(
                f"<tr><td>{html.escape(record_type.label)}</td>"
                f"<td>{html.escape(cells)}</td></tr>"
            )
    if not rows:
        empty = html.escape(state.text("ui.no_records"))
        return f'<div class="records-empty">{empty}</div>'
    head = (
        f"<thead><tr><th>{html.escape(state.text('ui.column_record_type'))}</th>"
        f"<th>{html.escape(state.text('ui.column_values'))}</th></tr></thead>"
    )
    return (
        '<div class="records-wrap"><table class="records">'
        f"{head}<tbody>{''.join(rows)}</tbody></table></div>"
    )


# -- rendering a turn --------------------------------------------------------


def _status_of(state: UIState, turn: Turn) -> str:
    if turn.kind == "choose":
        return (
            f"{state.text('ui.choose_heading')}\n{turn.message}\n\n"
            f"{state.text('ui.choose_hint')}"
        )
    if turn.kind == "question":
        prefix = f"_{turn.message}_\n\n" if turn.message else ""
        return (
            f"{prefix}{state.text('ui.missing_heading')}\n{turn.prompt_text()}\n\n"
            f"{state.text('ui.missing_hint')}"
        )
    if turn.kind == "confirm":
        return f"{state.text('ui.ready_heading')}\n{state.text('ui.ready_hint')}"
    return f"### {turn.message}"


def _panel_of(state: UIState, turn: Turn) -> str:
    """What is on the record so far, for the right-hand panel.

    While the record type is still open there are no field values yet, so the
    panel shows the words being held instead — the visible proof that nothing
    was thrown away.
    """
    if turn.kind == "choose":
        spoken = "\n".join(f"> {said}" for said in state.session.said)
        return f"{state.text('ui.kept_heading')}\n\n{spoken}"
    return _format_draft(state, turn.values, turn.items, turn.record_type)


def _choices_of(state: UIState, turn: Turn) -> dict[str, Any]:
    """Show the record-type list only while one is being asked for."""
    if turn.kind != "choose":
        return gr.update(visible=False, choices=[], value=None)
    labels = [
        (
            state.text("ui.choose_suggested", label=option.label)
            if option.suggested
            else option.label,
            option.record_type_id,
        )
        for option in turn.options
    ]
    return gr.update(visible=True, choices=labels, value=None)


def _fields_of(state: UIState, turn: Turn) -> list[tuple[str, str]]:
    """Every value of the draft that can be corrected, as (label, key).

    Empty fields are offered too: a value that was said and missed is
    corrected by entering it. A field of a repeated item is offered once per
    item, keyed ``name@index``.
    """
    record_type = turn.record_type
    if record_type is None or turn.kind not in ("question", "confirm"):
        return []
    options = [(decl.label, decl.name) for decl in record_type.fields]
    if record_type.repeat is not None:
        for index in range(len(turn.items)):
            item = state.text("ui.item", index=index + 1)
            options.extend(
                (f"{item} · {decl.label}", f"{decl.name}@{index}")
                for decl in record_type.repeat.fields
            )
    return options


def _correction_of(state: UIState, turn: Turn) -> tuple[Any, Any, Any]:
    """The correction panel: offered while there is a draft, emptied each turn."""
    options = _fields_of(state, turn)
    return (
        gr.update(visible=bool(options)),
        gr.update(choices=options, value=None),
        gr.update(value=""),
    )


def _split_key(key: str) -> tuple[str, int | None]:
    name, _, index = key.partition("@")
    return name, int(index) if index else None


def _untouched() -> tuple[Any, Any, Any]:
    return gr.update(), gr.update(), gr.update()


def _closed() -> tuple[Any, Any, Any]:
    return gr.update(visible=False), gr.update(choices=[], value=None), ""


def build_app(settings: Settings) -> gr.Blocks:
    state = UIState(settings)
    text = state.text
    yes_no = (text("value.affirmed"), text("value.denied"))

    def render(turn: Turn) -> Screen:
        return (
            _status_of(state, turn),
            _panel_of(state, turn),
            _choices_of(state, turn),
            _records_html(state),
            *_correction_of(state, turn),
        )

    def unchanged(notice: str) -> Screen:
        """Report an unusable input while leaving the conversation standing.

        The correction panel is left as it is, so a refused value stays in the
        box to be fixed rather than typed again.
        """
        turn = state.session.current_turn
        if turn is None:
            panel = _format_draft(state, {}, [])
            return notice, panel, gr.update(), _records_html(state), *_untouched()
        status, panel, choices, records, *_ = render(turn)
        if notice:
            status = f"{notice}\n\n{status}"
        return status, panel, choices, records, *_untouched()

    def survives(what: str, run: Callable[[], Turn]) -> Screen:
        """Run a step that talks to a model, and keep the screen if it fails.

        The local server can be restarted, a request can time out, and a small
        model can exhaust its retries on malformed JSON. Left unhandled, any of
        those reaches the event handler as a raw error and leaves every panel
        showing something that is no longer true — the exact failure the rest of
        this module is built to avoid. The session itself is unharmed, so the
        recovery is to say so and re-render the outstanding question.
        """
        try:
            return render(run())
        except Exception:
            log.exception("%s failed", what)
            return unchanged(text("ui.model_failed"))

    def on_record(audio: tuple[int, Any] | None) -> tuple[str, *Screen]:
        """Transcribe, then advance the session by one turn."""
        if audio is None:
            return ("", *unchanged(text("ui.no_recording")))

        sample_rate, samples = audio
        session = state.session
        pending = session.pending_fields
        record_type = session.record_type

        # Durable first: the recording survives whatever happens next.
        capture = state.store.save_audio(
            samples,
            sample_rate,
            session_id=session.id,
            domain=state.domain.name,
            turn=session.awaiting,
            record_type=record_type.id if record_type else None,
            pending_fields=pending,
        )
        try:
            transcript = state.transcriber.transcribe_array(
                samples,
                sample_rate,
                record_type=record_type,
                pending_fields=pending,
            )
        except Exception:
            # The audio is already on disk, so this costs a retry, not a record.
            log.exception("Transcription failed for capture %s", capture.id)
            return ("", *unchanged(text("ui.model_failed")))
        state.store.append(capture.with_transcript(transcript.text, transcript.meta()))

        if transcript.silent:
            return ("", *unchanged(text("ui.too_quiet")))
        if not transcript.text.strip():
            return ("", *unchanged(text("ui.nothing_recognised")))

        return (
            transcript.text,
            *survives(
                "Turn",
                lambda: asyncio.run(
                    session.submit(transcript.text, capture_id=capture.id)
                ),
            ),
        )

    def on_choose(record_type_id: str | None) -> Screen:
        """Settle the record type from the list, without asking the model again."""
        if not record_type_id:
            return unchanged("")
        return survives(
            "Record type choice",
            lambda: asyncio.run(state.session.choose(record_type_id)),
        )

    def on_save() -> Screen:
        turn = state.session.confirm()
        if turn.kind == "failed":
            # The draft survives a refused write, so the screen must too.
            return unchanged(f"_{turn.message}_")
        state.reset()
        return (
            f"### {turn.message}",
            text("ui.no_values"),
            gr.update(visible=False, choices=[], value=None),
            _records_html(state),
            *_closed(),
        )

    def on_discard() -> tuple[None, str, *Screen]:
        state.reset()
        return (
            None,
            "",
            "",
            text("ui.no_values"),
            gr.update(visible=False, choices=[], value=None),
            _records_html(state),
            *_closed(),
        )

    def on_pick(key: str | None) -> str:
        """Put the field's current value in the box, to be edited, not retyped."""
        draft = state.session.draft
        if not key or draft is None:
            return ""
        name, item = _split_key(key)
        if item is not None and item >= len(draft.items):
            return ""
        current = (draft.values if item is None else draft.items[item]).get(name)
        return "" if is_blank(current) else format_value(current, yes_no)

    def on_correct(key: str | None, typed: str) -> Screen:
        """Apply a value entered by hand. No model is involved."""
        turn = state.session.current_turn
        if not key or turn is None or turn.record_type is None:
            return unchanged("")
        name, item = _split_key(key)
        try:
            decl = turn.record_type.field(name)
        except KeyError:
            log.warning("Correction offered for an unknown field %r", name)
            return unchanged("")
        label = dict((k, v) for v, k in _fields_of(state, turn)).get(key, decl.label)
        corrected = state.session.correct(
            name, parse_value(decl, typed, yes_no), item=item
        )
        if corrected.kind == "failed":
            return unchanged(f"_{corrected.message}_")
        status, *rest = render(corrected)
        return (f"{text('ui.corrected', label=label)}\n\n{status}", *rest)

    # Gradio reports a launch to api.gradio.app and huggingface.co unless this
    # is off. It carries no recording and no transcript, but "no hosted call"
    # is the property this system claims, and a property with an exception is
    # not a property.
    with gr.Blocks(title=text("ui.title"), analytics_enabled=False) as demo:
        gr.Markdown(
            f"# {text('ui.title')}\n"
            + text(
                "ui.subtitle",
                name=state.domain.name,
                version=state.domain.version,
                count=len(state.domain.record_types),
                model=settings.llm.model,
            )
        )

        with gr.Row():
            with gr.Column(scale=1):
                audio_input = gr.Audio(
                    sources=["microphone"], type="numpy", label=text("ui.record")
                )
                with gr.Row():
                    discard_btn = gr.Button(text("ui.discard"))
                    save_btn = gr.Button(text("ui.save"), variant="primary")
                transcript_box = gr.Textbox(
                    label=text("ui.transcript"), interactive=False
                )

            with gr.Column(scale=1):
                status = gr.Markdown("")
                choices = gr.Radio(
                    choices=[], label=text("ui.choose_label"), visible=False
                )
                draft = gr.Markdown(text("ui.no_values"), label=text("ui.draft"))
                with gr.Column(visible=False) as fix_panel:
                    fix_field = gr.Dropdown(choices=[], label=text("ui.correct_field"))
                    fix_value = gr.Textbox(label=text("ui.correct_value"))
                    fix_btn = gr.Button(text("ui.correct"))

        gr.Markdown(text("ui.records_heading"))
        records = gr.HTML(_records_html(state))

        turn_outputs = [
            status,
            draft,
            choices,
            records,
            fix_panel,
            fix_field,
            fix_value,
        ]
        audio_input.stop_recording(
            on_record,
            inputs=[audio_input],
            outputs=[transcript_box, *turn_outputs],
        )
        choices.input(on_choose, inputs=[choices], outputs=turn_outputs)
        save_btn.click(on_save, outputs=turn_outputs).then(
            lambda: None, outputs=audio_input
        )
        discard_btn.click(
            on_discard, outputs=[audio_input, transcript_box, *turn_outputs]
        )
        fix_field.input(on_pick, inputs=[fix_field], outputs=[fix_value])
        fix_btn.click(on_correct, inputs=[fix_field, fix_value], outputs=turn_outputs)
        fix_value.submit(
            on_correct, inputs=[fix_field, fix_value], outputs=turn_outputs
        )

    return demo


def launch(settings: Settings | None = None) -> None:
    settings = settings or load_settings()
    # In the background, so the page is reachable immediately: loading the
    # weights takes longer than the speaker takes to reach the microphone, and
    # by the time they have spoken the model is resident.
    threading.Thread(target=preload, args=(settings,), daemon=True).start()
    # Never a public share link: it would relay the microphone through
    # Gradio's servers, and the interface is meant to stay on this machine.
    build_app(settings).launch(share=False, server_port=settings.ui.port, css=CSS)
