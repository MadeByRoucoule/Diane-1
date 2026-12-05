from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from threading import Thread, Event
from time import monotonic

import numpy as np
from prompt_toolkit import Application
from prompt_toolkit.data_structures import Point
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.input import Input
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import HSplit, Layout, VSplit, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.mouse_events import MouseEvent, MouseEventType, MouseButton
from prompt_toolkit.output import Output
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth

from architecture import ACTIVATIONS, INITIALIZATIONS, OPTIMIZERS, MAX_HIDDEN_LAYERS, NetworkConfig
from definitions import VERSION
from application import Laboratory
from dataset import (DigitsDataset, ImageDataset, DATASETS, IDX_FILES, download_dataset,
                     load_idx_dataset, load_image_folder, preprocess_image)
from drawing import DrawingCanvas
from PIL import Image
from network import NeuralNetwork
from definitions import DigitSample, EpochMetrics, Evaluation, PathInput, Probe, TrainingSettings

from textwrap import wrap
from collections.abc import Sequence


class DianeTUI:
    PAGES = ('Overview', 'Architecture', 'Training', 'Inference', 'Network', 'Datasets', 'Drawing', 'Evaluation', 'Models', 'Settings', 'Exit')
    STYLE = Style.from_dict({
        '': 'bg:#000000 #dddddd',
        'accent': '#60a5fa bold',
        'muted': '#818181',
        'line': '#3b3b3b',
        'heading': '#eeeeee bold',
        'selected': 'bg:#18334e #a9d2ff bold',
        'button': '#eeeeee',
        'positive': '#60a5fa',
        'negative': '#ffad85',
        'wire': '#8d97a4',
    })
    def __init__(
        self,
        network: NeuralNetwork,
        dataset: ImageDataset,
        root: PathInput,
        *,
        input: Input | None = None,
        output: Output | None = None,
    ) -> None:
        self.network = network
        self.dataset = dataset
        self.root = Path(root)
        self.laboratory = Laboratory(network, dataset, self.root)
        self.trainer = self.laboratory.trainer
        self.models_dir = self.laboratory.models_dir
        self.page = 'Overview'
        self.menu_index = 0
        self.action_index = 0
        self.scroll_row: int | None = None
        self.zone = 'menu'
        self.editing: str | None = None
        self.edit_text = ''
        self.settings: TrainingSettings = {
            'epochs': 100,
            'rate': network.learning_rate,
            'batch': 32,
            'patience': 15,
            'autosave': True,
        }
        self.split = 'test'
        self.sample_index = 0
        self.sample: Probe | None = None
        self.evaluation: Evaluation | None = None
        self.history: list[EpochMetrics] = []
        self.training = False
        self.status = 'Ready'
        self.progress = 0.0
        self.eta = 0.0
        self.best_epoch: int | None = None
        self.last_duration: float | None = None
        self.model_page = 0
        self.model_name = 'Unsaved model'
        self.selected_model: Path | None = None
        self.confirm_reset = False
        self.confirm_architecture = False
        self.main_rows: list[StyleAndTextTuples] = []
        self.actions: list[Callable[[], None]] = []
        self.action_rows: list[int] = []
        self.editor_layer = 0
        self.sync_draft()
        self.dataset_cache = self.root / '.datasets'
        self.dataset_choice = 'digits'
        self.dataset_folder = ''
        self.custom_width, self.custom_height = 28, 28
        self.custom_invert = 'auto'
        self.dataset_loading = False
        self.dataset_cancel = Event()
        self.pending_dataset: tuple[ImageDataset | None, str | None] | None = None
        self.dataset_message = 'Choose a dataset. Activation resets weights.'
        self.browse_class: int | None = None
        self.image_path = ''
        self.canvas = DrawingCanvas(self.dataset.image_shape)
        self.drawing_probe: Probe | None = None
        self.drawing_cursor_screen = Point(0, 0)
        self.matrix_page = 0
        self.keys = self.bindings()
        self.menu_control = FormattedTextControl(
            self.render_menu,
            focusable=True,
            show_cursor=False,
            get_cursor_position=lambda: Point(0, self.menu_index + 2),
        )
        self.main_control = FormattedTextControl(
            self.render_main,
            focusable=True,
            show_cursor=False,
            get_cursor_position=self.main_cursor,
        )
        body = VSplit([
            Window(self.menu_control, width=19, wrap_lines=False),
            Window(width=1, char='│', style='class:line'),
            Window(self.main_control, wrap_lines=False, right_margins=[]),
        ])
        layout = Layout(HSplit([
            Window(FormattedTextControl(self.render_header), height=2),
            Window(height=1, char='─', style='class:line'),
            body,
            Window(height=1, char='─', style='class:line'),
            Window(FormattedTextControl(self.render_footer), height=2),
        ]), focused_element=self.menu_control)
        self.app: Application[None] = Application(
            layout=layout,
            key_bindings=self.keys,
            style=self.STYLE,
            full_screen=True,
            mouse_support=True,
            input=input,
            output=output,
        )
        self.inspect_sample()
    def run(self) -> None:
        self.app.run()
    def invalidate(self) -> None:
        self.app.invalidate()
    def bindings(self) -> KeyBindings:
        keys = KeyBindings()
        normal = Condition(lambda: self.editing is None)
        editing = Condition(lambda: self.editing is not None)
        canvas = Condition(lambda: self.page == 'Drawing' and self.zone == 'canvas' and self.editing is None)

        @keys.add('up', filter=normal)
        def up(event: KeyPressEvent) -> None:
            self.move_canvas(0, -1) if self.zone == 'canvas' and self.page == 'Drawing' else self.move(-1)

        @keys.add('down', filter=normal)
        def down(event: KeyPressEvent) -> None:
            self.move_canvas(0, 1) if self.zone == 'canvas' and self.page == 'Drawing' else self.move(1)

        @keys.add('left', filter=normal)
        def left(event: KeyPressEvent) -> None:
            self.move_canvas(-1, 0) if self.zone == 'canvas' and self.page == 'Drawing' else self.focus('menu')

        @keys.add('right', filter=normal)
        def right(event: KeyPressEvent) -> None:
            self.move_canvas(1, 0) if self.zone == 'canvas' and self.page == 'Drawing' else self.focus('main')

        @keys.add('tab', filter=normal)
        @keys.add('s-tab', filter=normal)
        def tab(event: KeyPressEvent) -> None:
            zones = ('menu', 'canvas', 'main') if self.page == 'Drawing' else ('menu', 'main')
            self.focus(zones[(zones.index(self.zone) + 1) % len(zones)])

        @keys.add('pagedown', filter=normal)
        def page_down(event: KeyPressEvent) -> None:
            self.scroll(1)

        @keys.add('pageup', filter=normal)
        def page_up(event: KeyPressEvent) -> None:
            self.scroll(-1)

        @keys.add('enter', filter=normal)
        def enter(event: KeyPressEvent) -> None:
            if self.zone == 'canvas':
                self.paint_cursor()
            elif self.zone == 'menu':
                self.select_page(self.menu_index)
            else:
                self.activate(self.action_index)

        @keys.add('escape', filter=normal)
        def escape(event: KeyPressEvent) -> None:
            self.focus('menu')

        @keys.add('c-c')
        def cancel(event: KeyPressEvent) -> None:
            if self.dataset_loading:
                self.dataset_cancel.set()
                self.dataset_message = 'Cancelling download...'
            elif self.training:
                self.cancel_training()
            elif self.editing is not None:
                self.editing = None
            else:
                self.app.exit()

        @keys.add('escape', filter=editing)
        def abort_edit(event: KeyPressEvent) -> None:
            self.editing = None
            self.status = 'Edit cancelled'

        @keys.add('backspace', filter=editing)
        def backspace(event: KeyPressEvent) -> None:
            self.edit_text = self.edit_text[:-1]

        @keys.add('c-a', filter=editing)
        def clear_value(event: KeyPressEvent) -> None:
            self.edit_text = ''

        @keys.add('enter', filter=editing)
        def commit(event: KeyPressEvent) -> None:
            self.finish_edit()

        @keys.add(Keys.Any, filter=editing)
        def type_value(event: KeyPressEvent) -> None:
            if self.editing in ('model_name', 'dataset_path', 'image_path'):
                if event.data and all(char.isprintable() for char in event.data):
                    limit = 105 if self.editing == 'model_name' else 1024
                    self.edit_text = (self.edit_text + event.data)[:limit]
            elif event.data and all(character.isdigit() or character in '.-+eE' for character in event.data):
                self.edit_text += event.data

        @keys.add(' ', filter=canvas)
        def paint(event: KeyPressEvent) -> None:
            self.paint_cursor()

        @keys.add('d', filter=canvas)
        def draw_mode(event: KeyPressEvent) -> None:
            self.canvas.draw_on_move = not self.canvas.draw_on_move
            self.invalidate()

        @keys.add('e', filter=canvas)
        def eraser(event: KeyPressEvent) -> None:
            self.toggle_eraser()

        @keys.add('u', filter=canvas)
        def undo(event: KeyPressEvent) -> None:
            self.change_canvas('undo')

        @keys.add('c', filter=canvas)
        def clear(event: KeyPressEvent) -> None:
            self.change_canvas('clear')

        return keys
    def focus(self, zone: str) -> None:
        self.zone = zone
        self.app.layout.focus(self.menu_control if zone == 'menu' else self.main_control)
        self.invalidate()
    def scroll(self, direction: int) -> None:
        self.focus('main')
        self.build_page()
        start = self.main_cursor().y
        step = max(1, self.app.output.get_size().rows - 9)
        self.scroll_row = max(0, min(len(self.main_rows) - 1, start + direction * step))
        self.invalidate()
    def move(self, offset: int) -> None:
        self.scroll_row = None
        if self.zone == 'menu':
            self.menu_index = (self.menu_index + offset) % len(self.PAGES)
        else:
            self.build_page()
            if self.actions:
                self.action_index = (self.action_index + offset) % len(self.actions)
        self.invalidate()
    def select_page(self, index: int) -> None:
        page = self.PAGES[index]
        if page == 'Exit':
            if self.dataset_loading:
                self.dataset_cancel.set()
                self.status = 'Wait for dataset loading to cancel before exiting.'
                return
            if self.training:
                self.status = 'Cancel training before exiting.'
                self.invalidate()
                return
            self.app.exit()
            return
        self.canvas.end_stroke()
        self.menu_index = index
        self.page = page
        self.action_index = 0
        self.scroll_row = None
        self.model_page = 0
        self.editing = None
        self.confirm_reset = False
        self.confirm_architecture = False
        self.focus('canvas' if page == 'Drawing' else 'main')
    def open_page(self, name: str) -> None:
        self.select_page(self.PAGES.index(name))
    def activate(self, index: int) -> None:
        self.scroll_row = None
        self.build_page()
        if 0 <= index < len(self.actions):
            self.action_index = index
            try:
                self.actions[index]()
            except Exception as error:
                self.status = f'Error: {error}'
        self.invalidate()
    def mouse_action(self, callback: Callable[[], None]) -> Callable[[MouseEvent], None]:
        def handler(event: MouseEvent) -> None:
            if event.event_type == MouseEventType.MOUSE_UP:
                callback()
                self.invalidate()
            return None
        return handler
    def render_header(self) -> StyleAndTextTuples:
        return [
            ('class:accent', '  ◈  D I A N E'),
            ('class:muted', '   /   Neural Network Laboratory\n'),
            ('class:muted', f'  v{VERSION} / NumPy / {self.dataset.name} {self.dataset.image_shape[1]}x{self.dataset.image_shape[0]}'),
            ('class:heading', f'   /   {self.page.upper()}'),
        ]
    def render_footer(self) -> StyleAndTextTuples:
        message = 'TRAINING  ·  Ctrl+C cancels' if self.training else self.status
        if self.page == 'Drawing' and self.zone == 'canvas' and self.editing is None:
            hint = 'Arrows move / Space paint / D draw / E erase / U undo / Tab tools'
        elif self.editing:
            hint = 'Type a value  ·  Enter confirm  ·  Esc cancel'
        else:
            hint = '↑↓ Move  ←→/Tab Pane  Enter Select  Mouse Click  Esc Menu'
        message_width = max(1, self.app.output.get_size().columns - 5)
        return [
            ('class:accent', '  › '),
            ('', message[:message_width] + '\n'),
            ('class:muted', '  ' + hint),
        ]
    def render_menu(self) -> StyleAndTextTuples:
        result = [('class:muted', '\n  WORKSPACE\n')]
        for index, name in enumerate(self.PAGES):
            selected = self.zone == 'menu' and index == self.menu_index
            prefix = '›' if name == self.page or selected else ' '
            style = 'class:selected' if selected else 'class:accent' if name == self.page else 'class:button'
            result.append((
                style,
                f' {prefix} {name:<15}',
                self.mouse_action(lambda i=index: self.select_page(i)),
            ))
            result.append(('', '\n'))
        return result
    def line(self, text: str = '', style: str = '') -> None:
        self.main_rows.append([(style, '  ' + str(text) + '\n')])
    def section(self, name: str) -> None:
        self.line('┌─ ' + name.upper(), 'class:muted')
    def button(self, label: str, callback: Callable[[], None]) -> None:
        index = len(self.actions)
        self.actions.append(callback)
        self.action_rows.append(len(self.main_rows))
        selected = self.zone == 'main' and index == self.action_index
        style = 'class:selected' if selected else 'class:button'
        prefix = '›' if selected else ' '
        self.main_rows.append([
            (style, f'  {prefix} [ {label} ] ', self.mouse_action(lambda: self.click_action(index))),
            ('', '\n'),
        ])
    def click_action(self, index: int) -> None:
        self.focus('main')
        self.activate(index)
    def main_cursor(self) -> Point:
        if self.page == 'Drawing' and self.zone == 'canvas':
            return self.drawing_cursor_screen
        if self.zone == 'main' and self.scroll_row is not None:
            return Point(0, min(self.scroll_row, max(0, len(self.main_rows) - 1)))
        if self.zone == 'main' and self.action_rows:
            return Point(0, self.action_rows[min(self.action_index, len(self.action_rows) - 1)])
        return Point(0, 0)
    def render_main(self) -> StyleAndTextTuples:
        self.build_page()
        return [fragment for row in self.main_rows for fragment in row]
    def build_page(self) -> None:
        self.finish_dataset_load()
        self.main_rows = []
        self.actions = []
        self.action_rows = []
        getattr(self, 'page_' + self.page.lower())()
        width = max(1, self.app.output.get_size().columns - 20)
        self.main_rows = [self.fit_row(row, width) + [('', '\n')] for row in self.main_rows]
        if self.actions:
            self.action_index = min(self.action_index, len(self.actions) - 1)
    def columns(
        self,
        left: Callable[[], None],
        right: Callable[[], None],
        minimum: int = 60,
        left_width: int | None = None,
    ) -> None:
        width = self.app.output.get_size().columns - 20
        if width < minimum:
            left()
            self.line()
            right()
            return
        left()
        left_rows = self.main_rows
        self.main_rows = []
        right()
        right_rows = self.main_rows
        left_width = left_width or (width - 3) // 2
        right_width = width - left_width - 3
        rows = []
        for row in range(max(len(left_rows), len(right_rows))):
            first = self.fit_row(left_rows[row] if row < len(left_rows) else [], left_width)
            second = self.fit_row(right_rows[row] if row < len(right_rows) else [], right_width)
            rows.append(first + [('class:line', ' │ ')] + second + [('', '\n')])
        self.main_rows = rows
    @staticmethod
    def fit_row(fragments: StyleAndTextTuples, width: int) -> StyleAndTextTuples:
        result = []
        used = 0
        for style, text, *handler in fragments:
            kept = ''
            for char in text.rstrip('\n'):
                size = get_cwidth(char)
                if used + size > width:
                    break
                kept += char
                used += size
            if kept:
                result.append((style, kept, *handler))
            if used >= width:
                break
        result.append(('', ' ' * (width - used)))
        return result

    def change_model_page(self, delta: int, pages: int) -> None:
        self.model_page = (self.model_page + delta) % pages

    def start_edit(self, key: str) -> None:
        self.editing = key
        if self.training:
            self.editing = None
            return
        if key == 'dataset_path':
            value = self.dataset_folder
        elif key == 'image_path':
            value = self.image_path
        elif key in ('custom_width', 'custom_height'):
            value = getattr(self, key)
        elif key == 'model_name':
            if self.selected_model is None:
                self.editing = None
                return
            value = self.selected_model.stem
        elif key == 'arch_neurons':
            value = self.draft['architecture'][self.editor_layer + 1]
        elif key.startswith('arch_'):
            value = self.draft[key[5:]]
            value = 42 if value is None else value
        else:
            value = self.sample_index if key == 'index' else self.settings[key]
        self.edit_text = str(value)
        self.status = 'Editing value; Backspace to change.'
    def finish_edit(self) -> None:
        key = self.editing
        try:
            if key == 'dataset_path':
                self.dataset_folder = self.edit_text.strip().strip('"')
                self.editing = None
                self.status = 'Folder set. Activate to load it.'
                return
            if key == 'image_path':
                path = self.edit_text.strip().strip('"')
                image = preprocess_image(path, self.dataset.image_shape, self.dataset.preprocessing)
                self.canvas.set_image(image)
                self.image_path = path
                self.editing = None
                self.refresh_drawing()
                return
            if key in ('custom_width', 'custom_height'):
                value = int(self.edit_text)
                if not 1 <= value <= 64:
                    raise ValueError('Image dimensions must be 1-64.')
                setattr(self, key, value)
                self.editing = None
                return
            if key == 'model_name':
                self.rename_selected_model()
                return
            if key and key.startswith('arch_'):
                self.finish_architecture_edit(key)
                return
            value = float(self.edit_text) if key == 'rate' else int(self.edit_text)
            if key == 'index':
                if not 0 <= value < len(self.dataset.get_split(self.split)):
                    raise ValueError('Index out of range.')
                self.sample_index = value
                self.inspect_sample()
            else:
                minimum = {'patience': 0, 'rate': 1e-12}.get(key, 1)
                if not np.isfinite(value) or value < minimum:
                    raise ValueError('Invalid value.')
                self.settings[key] = value
            self.editing = None
            self.status = 'Value updated.'
        except (ValueError, OSError) as error:
            self.status = f'Invalid value: {error}'
    def toggle_autosave(self) -> None:
        self.settings['autosave'] = not self.settings['autosave']
    def cycle_split(self) -> None:
        splits = ('test', 'validation', 'train')
        self.split = splits[(splits.index(self.split) + 1) % len(splits)]
        self.sample_index = 0
        if self.page == 'Datasets' and self.browse_class is not None:
            indices = self.filtered_sample_indices()
            if len(indices):
                self.sample_index = int(indices[0])
        self.inspect_sample()
    def change_sample(self, delta: int) -> None:
        self.sample_index = (self.sample_index + delta) % len(self.dataset.get_split(self.split))
        self.inspect_sample()
    def random_sample(self) -> None:
        self.sample_index = int(np.random.default_rng().integers(len(self.dataset.get_split(self.split))))
        self.inspect_sample()
    def random_inference(self) -> None:
        self.open_page('Inference')
        if not self.training:
            self.random_sample()
    def probe(self, split: str, index: int) -> Probe:
        return self.laboratory.probe(split, index)
    def inspect_sample(self) -> None:
        if not self.training:
            self.sample = self.probe(self.split, self.sample_index)
            self.status = f'{self.split} sample {self.sample_index} · predicted {self.sample["prediction"]}'
    def start_training(self) -> None:
        if self.training or self.dataset_loading:
            return
        self.editing = None
        settings = self.settings.copy()
        self.network.learning_rate = settings['rate']
        self.drawing_probe = None
        self.trainer.cancel_training = False
        self.training = True
        self.history = []
        self.progress = 0.0
        self.eta = 0.0
        self.best_epoch = None
        self.evaluation = None
        self.model_name = 'Unsaved model'
        self.status = 'Training started'
        self.worker = Thread(target=self.train_worker, args=(settings,), daemon=True)
        self.worker.start()
        self.invalidate()
    def train_worker(self, settings: TrainingSettings) -> None:
        started = monotonic()
        last_refresh = 0.0

        def callback(progress: float, epoch: int, total: int, eta: float, metrics: EpochMetrics) -> None:
            nonlocal last_refresh
            self.history = self.history + [metrics]
            self.progress = progress
            self.eta = eta
            self.best_epoch = self.trainer.best_epoch
            now = monotonic()
            if now - last_refresh >= 0.08 or epoch == total:
                self.sample = self.probe('validation', 0)
                self.invalidate()
                last_refresh = now

        try:
            completed = self.trainer.train(
                self.dataset.training,
                settings['epochs'],
                callback,
                validation_data=self.dataset.validation,
                batch_size=settings['batch'],
                patience=settings['patience'] or None,
            )
            self.last_duration = monotonic() - started
            self.eta = 0.0
            if completed:
                self.progress = 1
                self.status = f'Training complete · {len(self.history)} epochs · {self.last_duration:.2f}s'
                if self.trainer.stopped_early:
                    self.status += ' · early stopping'
                if settings['autosave']:
                    self.write_model()
                    self.status += ' · saved'
            else:
                self.status = 'Training cancelled · partial weights retained'
            self.sample = self.probe(self.split, self.sample_index)
        except Exception as error:
            self.status = f'Training failed: {error}'
        finally:
            self.training = False
            self.invalidate()
    def cancel_training(self) -> None:
        self.trainer.cancel_training = True
        self.status = 'Cancellation requested'
        self.invalidate()
    def evaluate(self, split: str) -> None:
        if not self.training:
            result = self.laboratory.evaluate(split)
            self.evaluation = result
            self.status = f'{split} accuracy: {result["accuracy"]:.2%}'
    def model_files(self) -> list[Path]:
        return self.laboratory.model_files()
    def write_model(self) -> str:
        name = self.laboratory.save_model()
        self.model_name = name
        self.selected_model = self.models_dir / name
        return name
    def save_model(self) -> None:
        if not self.training:
            self.status = f'Saved {self.write_model()}'
    def load_model(self, path: Path) -> None:
        if not self.training and not self.dataset_loading:
            self.laboratory.load_model(path)
            self.model_name = path.name
            self.selected_model = path
            self.settings['rate'] = self.network.learning_rate
            self.sync_draft()
            self.drawing_probe = None
            self.history = []
            self.progress = 0.0
            self.eta = 0.0
            self.last_duration = None
            self.best_epoch = None
            self.evaluation = None
            self.inspect_sample()
            self.status = f'Loaded {path.name}'
    def reset_model(self) -> None:
        if self.training:
            return
        if not self.confirm_reset:
            self.confirm_reset = True
            self.status = 'Select Confirm reset to discard current weights.'
            return
        self.laboratory.reset()
        self.drawing_probe = None
        self.history = []
        self.best_epoch = None
        self.progress = 0.0
        self.eta = 0.0
        self.last_duration = None
        self.evaluation = None
        self.model_name = 'Unsaved model'
        self.confirm_reset = False
        self.inspect_sample()
        self.status = 'Network reset.'



    def page_overview(self) -> None:
        def left() -> None:
            self.section('Quick actions')
            self.button('Train network', lambda: self.open_page('Training'))
            self.button('Random inference', self.random_inference)
            self.button('Inspect network', lambda: self.open_page('Network'))
            self.button('Evaluate model', lambda: self.open_page('Evaluation'))
            self.button('Edit architecture', lambda: self.open_page('Architecture'))
            self.line()
            self.section('Model')
            for part in wrap(' -> '.join(map(str, self.network.architecture)), width=max(16, (self.app.output.get_size().columns - 23) // 2 - 2)):
                self.line(part, 'class:accent')
            self.line(f'{len(self.network.architecture) - 2} hidden layers')
            self.line(f'{self.network.config.parameter_count:,} parameters')
            self.line(f'{self.network.optimizer.upper()} / lr {self.network.learning_rate:g}', 'class:muted')
            for part in wrap(self.model_name, width=max(16, (self.app.output.get_size().columns - 23) // 2 - 2)):
                self.line(part, 'class:muted')
        def right() -> None:
            data = self.dataset.summary()
            self.section('Dataset')
            self.line(f"{data['total']:,} images / {self.dataset.name}")
            self.line(f"Train {data['train']} · Val {data['validation']}")
            self.line(f"Test {data['test']}")
            self.line()
            self.show_curves()
        self.columns(left, right)


    def shift_matrix(self, delta: int, pages: int) -> None:
        self.matrix_page = (self.matrix_page + delta) % pages

    def choose_dataset(self, key: str) -> None:
        if not self.dataset_loading and not self.training:
            self.dataset_choice = key
            self.editing = None

    def start_dataset_load(self, local: bool = False) -> None:
        if self.training or self.dataset_loading:
            self.status = 'Finish training or dataset loading first.'
            return
        self.editing = None
        self.dataset_cancel.clear()
        self.dataset_loading = True
        self.dataset_message = 'Preparing dataset...'
        kind, folder = self.dataset_choice, self.dataset_folder
        shape, invert = (self.custom_height, self.custom_width), self.custom_invert
        def progress(message: str) -> None:
            self.dataset_message = message
            self.invalidate()
        def load() -> None:
            try:
                if kind == 'digits':
                    dataset = DigitsDataset()
                elif kind == 'custom':
                    if not folder:
                        raise ValueError('Enter the folder containing your class subfolders first.')
                    dataset = load_image_folder(folder, shape, invert, progress, self.dataset_cancel)
                elif local:
                    if not folder:
                        raise ValueError('Enter the folder with the four IDX files first.')
                    dataset = load_idx_dataset(Path(folder).expanduser(), kind)
                else:
                    dataset = download_dataset(kind, self.dataset_cache, progress, self.dataset_cancel)
                if self.dataset_cancel.is_set():
                    raise InterruptedError('Dataset loading cancelled.')
                self.pending_dataset = (dataset, None)
            except Exception as error:
                self.pending_dataset = (None, str(error))
            self.invalidate()
        self.dataset_worker = Thread(target=load, daemon=True)
        self.dataset_worker.start()

    def finish_dataset_load(self) -> None:
        pending = self.pending_dataset
        if pending is None:
            return
        self.pending_dataset = None
        dataset, error = pending
        self.dataset_loading = False
        if error is not None:
            self.dataset_message = error
            self.status = 'Dataset unchanged: ' + error
            return
        try:
            self.laboratory.use_dataset(dataset)
        except Exception as error:
            self.dataset_message = str(error)
            self.status = 'Dataset unchanged: ' + str(error)
            return
        self.dataset = dataset
        self.split, self.sample_index, self.browse_class = 'test', 0, None
        self.canvas = DrawingCanvas(dataset.image_shape)
        self.drawing_probe = None
        self.history, self.evaluation = [], None
        self.progress, self.eta, self.best_epoch = 0., 0., None
        self.last_duration = None
        self.matrix_page = 0
        self.model_name = 'Unsaved model'
        self.settings['rate'] = self.network.learning_rate
        self.editing = None
        self.action_index, self.scroll_row = 0, None
        self.sync_draft()
        self.inspect_sample()
        self.dataset_message = f'Active: {dataset.name}. New weights initialized.'
        self.status = self.dataset_message

    def filtered_sample_indices(self) -> np.ndarray:
        indices = self.dataset.splits[self.split]
        if self.browse_class is None:
            return np.arange(len(indices))
        return np.flatnonzero(self.dataset.labels[indices] == self.browse_class)

    def cycle_browse_class(self) -> None:
        if self.training:
            return
        self.browse_class = 0 if self.browse_class is None else self.browse_class + 1
        if self.browse_class >= len(self.dataset.class_names):
            self.browse_class = None
        indices = self.filtered_sample_indices()
        if len(indices):
            self.sample_index = int(indices[0])
            self.inspect_sample()

    def browse_sample(self, delta: int | None = None) -> None:
        if self.training:
            return
        indices = self.filtered_sample_indices()
        if not len(indices):
            self.status = 'No samples in this class and split.'
            return
        where = np.flatnonzero(indices == self.sample_index)
        current = int(where[0]) if len(where) else 0
        position = int(np.random.default_rng().integers(len(indices))) if delta is None else (current + delta) % len(indices)
        self.sample_index = int(indices[position])
        self.inspect_sample()

    def cycle_custom_invert(self) -> None:
        options = ('auto', 'on', 'off')
        self.custom_invert = options[(options.index(self.custom_invert) + 1) % len(options)]

    def page_datasets(self) -> None:
        def catalog() -> None:
            self.section('Dataset catalog')
            for key, name in (('digits', 'Digits / 8x8'), ('mnist', 'MNIST / 28x28'),
                              ('fashion-mnist', 'Fashion-MNIST'), ('custom', 'Custom folders')):
                marker = '* ' if self.dataset_choice == key else ''
                self.button(marker + name, lambda k=key: self.choose_dataset(k))
            if self.dataset_loading:
                self.button('Cancel loading', self.dataset_cancel.set)
            elif not self.training:
                if self.dataset_choice != 'digits':
                    value = self.edit_text if self.editing == 'dataset_path' else self.dataset_folder
                    self.button('Folder: ' + (value[-10:] if value else 'enter path'), lambda: self.start_edit('dataset_path'))
                if self.dataset_choice == 'custom':
                    for key, label in (('custom_width', 'Width'), ('custom_height', 'Height')):
                        value = self.edit_text + '_' if self.editing == key else getattr(self, key)
                        self.button(f'{label}: {value}', lambda k=key: self.start_edit(k))
                    self.button('Invert: ' + self.custom_invert, self.cycle_custom_invert)
                self.button('Activate + reset', self.start_dataset_load)
                if self.dataset_choice in DATASETS:
                    self.button('Load local IDX files', lambda: self.start_dataset_load(local=True))
                    cached = all((self.dataset_cache / self.dataset_choice / name).exists() for name in IDX_FILES)
                    self.line('Cache ready' if cached else 'Download on activation', 'class:muted')
            text_width = max(15, (self.app.output.get_size().columns - 25)//2 - 2)
            for part in wrap(self.dataset_message, width=text_width)[:2]:
                self.line(part, 'class:muted')
        def explorer() -> None:
            self.section(self.dataset.name)
            counts = self.dataset.summary()
            height, width = self.dataset.image_shape
            self.line(f'{width}x{height} / {len(self.dataset.class_names)} classes', 'class:accent')
            self.line(f"{counts['train']:,} train / {counts['test']:,} test", 'class:muted')
            self.line(f"{counts['validation']:,} validation", 'class:muted')
            if not self.training:
                self.button('Split: ' + self.split, self.cycle_split)
                label = 'all' if self.browse_class is None else self.class_name(self.browse_class)
                self.button('Class: ' + label, self.cycle_browse_class)
            if self.sample:
                self.show_digit(self.sample, title=False, max_rows=7,
                                max_width=max(16, (self.app.output.get_size().columns - 25)//2))
                self.line('Label: ' + self.class_name(self.sample['label']), 'class:accent')
            if not self.training:
                self.button('Previous sample', lambda: self.browse_sample(-1))
                self.button('Next sample', lambda: self.browse_sample(1))
                self.button('Random sample', self.browse_sample)
        self.columns(catalog, explorer)

    def refresh_drawing(self) -> None:
        if not self.training:
            self.drawing_probe = self.laboratory.probe_image(self.canvas.pixels)
            self.status = 'Live: ' + self.class_name(self.drawing_probe['prediction']) + f" / {self.drawing_probe['confidence']:.1%}"
            self.invalidate()

    def move_canvas(self, dx: int, dy: int) -> None:
        if not self.training:
            changed = self.canvas.move(dx, dy)
            if changed:
                self.refresh_drawing()
            self.invalidate()

    def paint_cursor(self) -> None:
        if not self.training:
            self.canvas.begin_stroke(*self.canvas.cursor)
            self.canvas.end_stroke()
            self.refresh_drawing()

    def toggle_eraser(self) -> None:
        if not self.training:
            self.canvas.eraser = not self.canvas.eraser
            self.invalidate()

    def change_canvas(self, action: str) -> None:
        if not self.training:
            getattr(self.canvas, action)()
            self.refresh_drawing()

    def cycle_brush(self) -> None:
        self.canvas.brush = self.canvas.brush % 3 + 1
        self.invalidate()

    def drawing_mouse(self, x: int, y: int) -> Callable[[MouseEvent], None]:
        def handler(event: MouseEvent) -> None:
            if self.training:
                return
            self.focus('canvas')
            if event.event_type == MouseEventType.MOUSE_DOWN:
                self.canvas.begin_stroke(x, y, self.canvas.eraser or event.button == MouseButton.RIGHT)
            elif event.event_type == MouseEventType.MOUSE_MOVE:
                if event.button in (MouseButton.NONE, MouseButton.UNKNOWN):
                    self.canvas.end_stroke()
                    return
                self.canvas.stroke_to(x, y)
            elif event.event_type == MouseEventType.MOUSE_UP:
                if self.canvas.last_point is None:
                    self.canvas.begin_stroke(x, y)
                self.canvas.stroke_to(x, y)
                self.canvas.end_stroke()
            else:
                return
            self.refresh_drawing()
        return handler

    def inspect_drawing(self) -> None:
        self.refresh_drawing()
        self.sample = self.drawing_probe
        self.open_page('Network')

    def page_drawing(self) -> None:
        if self.training:
            self.section('Drawing paused')
            self.line('Finish or cancel training to run live inference.')
            return
        if self.drawing_probe is None:
            self.refresh_drawing()
        content_width = max(10, self.app.output.get_size().columns - 20)
        left_width = max(22, content_width - 27)
        height, width = self.canvas.pixels.shape
        board_height = 2 * max(1, self.app.output.get_size().rows - 10)
        scale = min(max(1, left_width-4) / width, board_height / height)
        screen_width, screen_height = max(1, round(width*scale)), max(1, round(height*scale))
        preview = np.asarray(Image.fromarray(np.uint8(self.canvas.pixels * 255)).resize((screen_width, screen_height), Image.Resampling.NEAREST if scale >= 1 else Image.Resampling.BOX))
        def board() -> None:
            self.section('Draw / ' + ('eraser' if self.canvas.eraser else 'pen'))
            self.line('+' + '-' * screen_width + '+', 'class:line')
            for y in range(0, screen_height, 2):
                row = [('class:line', '  |')]
                for x in range(screen_width):
                    top = int(preview[y, x])
                    bottom = int(preview[y+1, x]) if y+1 < screen_height else 0
                    actual_x = min(width-1, int(x*width/screen_width))
                    actual_y = min(height-1, int(y*height/screen_height))
                    cursor_x = min(screen_width-1, int(self.canvas.cursor[0]*screen_width/width))
                    cursor_y = min(screen_height-1, int(self.canvas.cursor[1]*screen_height/height))//2
                    current = x == cursor_x and y//2 == cursor_y
                    style = f'fg:#{top:02x}{top:02x}{top:02x} bg:#{bottom:02x}{bottom:02x}{bottom:02x}'
                    if current and self.zone == 'canvas':
                        style = 'fg:#60a5fa bg:#18334e'
                    row.append((style, '+' if current and self.zone == 'canvas' else '\u2580', self.drawing_mouse(actual_x, actual_y)))
                self.main_rows.append(row + [('class:line', '|'), ('', '\n')])
            self.line('+' + '-' * screen_width + '+', 'class:line')
            mode = 'draw while moving' if self.canvas.draw_on_move else 'Space to paint'
            self.line(f'{width}x{height} / {mode}', 'class:muted')
            self.drawing_cursor_screen = Point(3 + min(screen_width-1, int(self.canvas.cursor[0]*screen_width/width)),
                                               2 + min(screen_height-1, int(self.canvas.cursor[1]*screen_height/height))//2)
        def tools() -> None:
            probe = self.drawing_probe
            self.section('Live prediction')
            self.line(self.class_name(probe['prediction']), 'class:accent')
            self.line(f"Confidence {probe['confidence']:.1%}")
            for index in np.argsort(probe['output'])[::-1][:3]:
                self.line(f"{self.class_name(int(index))[:12]:12} {probe['output'][index]:.1%}", 'class:muted')
            self.button('Clear', lambda: self.change_canvas('clear'))
            self.button('Undo', lambda: self.change_canvas('undo'))
            self.button('Pen' if self.canvas.eraser else 'Eraser', self.toggle_eraser)
            self.button(f'Brush: {self.canvas.brush}', self.cycle_brush)
            self.button('Center image', lambda: self.change_canvas('center'))
            self.button('Import image', lambda: self.start_edit('image_path'))
            if self.editing == 'image_path':
                available = max(8, content_width-left_width-8)
                self.line(self.edit_text[-available:] + '_', 'class:accent')
            self.button('Inspect network', self.inspect_drawing)
        self.columns(board, tools, minimum=60, left_width=left_width)

    def sync_draft(self) -> None:
        self.draft = self.network.config.to_dict()
        for key in ('architecture', 'activations', 'initializations'):
            self.draft[key] = list(self.draft[key])
        self.editor_layer = min(self.editor_layer, len(self.draft['activations']) - 1)
        self.confirm_architecture = False

    def draft_changed(self) -> None:
        self.confirm_architecture = False
        self.status = 'Draft updated. Apply to rebuild the network.'

    def select_editor_layer(self, delta: int) -> None:
        if not self.training:
            self.editor_layer = (self.editor_layer + delta) % len(self.draft['activations'])
            self.editing = None

    def cycle_architecture(self, key: str, choices: Sequence[str]) -> None:
        if self.training:
            return
        if key in ('activations', 'initializations'):
            if key == 'activations' and self.editor_layer == len(self.draft['activations']) - 1:
                return
            value = self.draft[key][self.editor_layer]
            self.draft[key][self.editor_layer] = choices[(choices.index(value) + 1) % len(choices)]
        else:
            value = self.draft[key]
            self.draft[key] = choices[(choices.index(value) + 1) % len(choices)]
            if key == 'optimizer':
                self.draft['learning_rate'] = {'sgd': 0.1, 'momentum': 0.01, 'rmsprop': 0.001, 'adam': 0.001}[self.draft[key]]
        self.draft_changed()

    def add_layer(self) -> None:
        if self.training:
            return
        if len(self.draft['architecture']) - 2 >= MAX_HIDDEN_LAYERS:
            self.status = f'Maximum {MAX_HIDDEN_LAYERS} hidden layers.'
            return
        index = self.editor_layer
        self.draft['architecture'].insert(index + 1, 16)
        self.draft['activations'].insert(index, 'relu')
        self.draft['initializations'].insert(index, 'auto')
        self.draft_changed()

    def remove_layer(self) -> None:
        if self.training or self.editor_layer == len(self.draft['activations']) - 1:
            return
        index = self.editor_layer
        del self.draft['architecture'][index + 1]
        del self.draft['activations'][index]
        del self.draft['initializations'][index]
        self.editor_layer = min(index, len(self.draft['activations']) - 1)
        self.draft_changed()

    def reorder_layer(self, delta: int) -> None:
        if self.training:
            return
        index, other = self.editor_layer, self.editor_layer + delta
        last_hidden = len(self.draft['activations']) - 2
        if not (0 <= index <= last_hidden and 0 <= other <= last_hidden):
            return
        sizes = self.draft['architecture']
        sizes[index + 1], sizes[other + 1] = sizes[other + 1], sizes[index + 1]
        for key in ('activations', 'initializations'):
            values = self.draft[key]
            values[index], values[other] = values[other], values[index]
        self.editor_layer = other
        self.draft_changed()

    def finish_architecture_edit(self, key: str) -> None:
        if self.training:
            self.editing = None
            return
        key = key[5:]
        value = int(self.edit_text) if key in ('neurons', 'seed') else float(self.edit_text)
        candidate = {**self.draft, 'architecture': list(self.draft['architecture'])}
        if key == 'neurons':
            if self.editor_layer == len(self.draft['activations']) - 1:
                raise ValueError('Output size is determined by the dataset classes.')
            candidate['architecture'][self.editor_layer + 1] = value
        else:
            candidate[key] = value
        NetworkConfig.from_dict(candidate)
        self.draft = candidate
        self.editing = None
        self.draft_changed()

    def toggle_seed(self) -> None:
        if not self.training:
            self.draft['seed'] = 42 if self.draft['seed'] is None else None
            self.draft_changed()

    def discard_draft(self) -> None:
        if not self.training:
            self.sync_draft()
            self.editing = None
            self.status = 'Draft restored from the active model.'

    def apply_architecture(self) -> None:
        if self.training or self.dataset_loading:
            return
        if self.editing is not None:
            self.status = 'Finish the edit with Enter, or cancel it with Esc, before applying.'
            return
        config = NetworkConfig.from_dict(self.draft)
        if not self.confirm_architecture:
            self.confirm_architecture = True
            self.status = 'Confirm rebuild: current weights and training history will be reset.'
            return
        self.laboratory.configure(config)
        self.drawing_probe = None
        self.settings['rate'] = self.network.learning_rate
        self.history = []
        self.best_epoch = None
        self.progress = 0.0
        self.eta = 0.0
        self.last_duration = None
        self.evaluation = None
        self.model_name = 'Unsaved model'
        self.sync_draft()
        self.inspect_sample()
        self.status = 'Architecture applied. New weights and optimizer initialized.'

    def page_architecture(self) -> None:
        if self.training:
            self.section('Architecture locked')
            self.line('Cancel or finish training before editing.')
            return
        def left() -> None:
            index = self.editor_layer
            output = index == len(self.draft['activations']) - 1
            self.section('Architecture draft')
            width = max(18, (self.app.output.get_size().columns - 23) // 2 - 2)
            for part in wrap(' -> '.join(map(str, self.draft['architecture'])), width=width):
                self.line(part, 'class:accent')
            self.button('Previous layer', lambda: self.select_editor_layer(-1))
            self.button('Next layer', lambda: self.select_editor_layer(1))
            self.line(f'Output / {len(self.dataset.class_names)} classes' if output else f'Hidden layer {index + 1}', 'class:accent')
            if not output:
                value = self.edit_text + '_' if self.editing == 'arch_neurons' else self.draft['architecture'][index + 1]
                self.button(f'Neurons: {value}', lambda: self.start_edit('arch_neurons'))
                self.button('Act: ' + self.draft['activations'][index], lambda: self.cycle_architecture('activations', ACTIVATIONS))
            else:
                self.line('Softmax / dataset classes', 'class:muted')
            self.button('Init: ' + self.draft['initializations'][index], lambda: self.cycle_architecture('initializations', INITIALIZATIONS))
            self.button('Insert hidden layer', self.add_layer)
            if not output:
                self.button('Remove layer', self.remove_layer)
                if index > 0:
                    self.button('Move layer earlier', lambda: self.reorder_layer(-1))
                if index < len(self.draft['activations']) - 2:
                    self.button('Move layer later', lambda: self.reorder_layer(1))
            self.line(f'{self.dataset.input_dim} inputs / {len(self.dataset.class_names)} outputs', 'class:muted')
        def right() -> None:
            self.section('Optimizer')
            self.button(self.draft['optimizer'].upper(), lambda: self.cycle_architecture('optimizer', OPTIMIZERS))
            fields = [('learning_rate', 'Rate')]
            optimizer = self.draft['optimizer']
            if optimizer == 'momentum':
                fields.append(('momentum', 'Momentum'))
            if optimizer == 'adam':
                fields.append(('beta1', 'Beta 1'))
            if optimizer in ('adam', 'rmsprop'):
                fields.extend([('beta2', 'Beta 2' if optimizer == 'adam' else 'Decay'), ('epsilon', 'Epsilon')])
            for key, label in fields:
                value = self.edit_text + '_' if self.editing == 'arch_' + key else f"{self.draft[key]:g}"
                self.button(f'{label}: {value}', lambda k=key: self.start_edit('arch_' + k))
            self.section('Initialization')
            self.button('Random seed' if self.draft['seed'] is None else 'Seeded / reproducible', self.toggle_seed)
            if self.draft['seed'] is not None:
                value = self.edit_text + '_' if self.editing == 'arch_seed' else self.draft['seed']
                self.button(f'Seed: {value}', lambda: self.start_edit('arch_seed'))
            try:
                config = NetworkConfig.from_dict(self.draft)
                self.line(f'{config.parameter_count:,} parameters', 'class:accent')
            except ValueError:
                self.line('Draft exceeds size limit', 'class:negative')
            self.button('Confirm rebuild' if self.confirm_architecture else 'Apply / reset weights', self.apply_architecture)
            self.button('Discard draft', self.discard_draft)
            self.line('Apply resets weights.', 'class:muted')
        self.columns(left, right)

    def page_training(self) -> None:
        def left() -> None:
            self.section('Configuration')
            if self.training:
                self.line('Configuration locked.', 'class:muted')
                self.button('Cancel training', self.cancel_training)
            else:
                fields = [
                    ('epochs', 'Epochs'),
                    ('rate', 'Learning rate'),
                    ('batch', 'Batch size'),
                    ('patience', 'Patience'),
                ]
                for key, label in fields:
                    value = self.edit_text + '▏' if self.editing == key else self.settings[key]
                    self.button(f'{label}: {value}', lambda k=key: self.start_edit(k))
                self.line('Patience 0 = disabled', 'class:muted')
                self.button('Autosave: ' + ('ON' if self.settings['autosave'] else 'OFF'), self.toggle_autosave)
                self.button('Start training', self.start_training)
            self.line()
            self.section('Progress')
            bar_width = max(10, (self.app.output.get_size().columns - 23) // 2 - 11)
            self.line(f'{self.bar(self.progress, bar_width)} {self.progress:6.1%}', 'class:accent')
            self.line(f'ETA {self.eta:.1f}s')
            self.line(f'Best epoch {self.best_epoch or "—"}')
        def right() -> None:
            self.show_curves()
            if self.sample:
                self.section('Live probe' if self.training else 'Last sample')
                self.line(
                    f"{self.sample['prediction']} vs {self.sample['label']}  ·  {self.sample['confidence']:.1%}",
                    'class:accent',
                )
                self.show_digit(self.sample, title=False)
        self.columns(left, right)


    def page_inference(self) -> None:
        def left() -> None:
            self.section('Sample')
            if not self.training:
                self.button(f'Split: {self.split}', self.cycle_split)
                index = self.edit_text + '▏' if self.editing == 'index' else self.sample_index
                self.button(f'Index: {index}', lambda: self.start_edit('index'))
                self.button('Previous sample', lambda: self.change_sample(-1))
                self.button('Next sample', lambda: self.change_sample(1))
                self.button('Random sample', self.random_sample)
            else:
                self.line('Live validation probe.', 'class:muted')
            if self.sample:
                self.line()
                self.show_digit(self.sample)
        def right() -> None:
            if self.sample:
                self.show_outputs(self.sample)
                self.line()
                self.button('Explore network', lambda: self.open_page('Network'))
        self.columns(left, right, minimum=58, left_width=max(26, (self.app.output.get_size().columns - 23) * 2 // 5))


    def page_network(self) -> None:
        sample = self.sample
        if not sample:
            self.line('No sample available.')
            return
        content_width = max(1, self.app.output.get_size().columns - 20)
        two_columns = content_width >= 60
        graph_width = content_width - 25 if two_columns else content_width
        topology = wrap(' -> '.join(map(str, self.network.architecture)), width=max(12, graph_width - 4))
        def diagram() -> None:
            self.section('All network layers')
            for part in topology:
                self.line(part, 'class:accent')
            budget = max(5, self.app.output.get_size().rows - 6 - len(topology) - 3)
            self.show_network_schema(sample, max(8, graph_width - 2), budget)
            self.line('+ / - weighted signals', 'class:muted')
        def digit() -> None:
            self.show_digit(sample)
            self.line('Pred: ' + self.class_name(sample['prediction']), 'class:accent')
            self.line('Actual: ' + self.class_name(sample['label']), 'class:muted')
            self.line(f"Confidence {sample['confidence']:.1%}")
            ranking = list(range(len(sample['output']))) if len(sample['output']) <= 10 else list(np.argsort(sample['output'])[::-1][:9])
            for start in range(0, len(ranking), 3):
                row = [('', '  ')]
                for index in ranking[start:start + 3]:
                    style = 'class:accent' if index == sample['prediction'] else 'class:muted'
                    row.append((style, f"{index}:{sample['output'][index]:3.0%} "))
                self.main_rows.append(row + [('', '\n')])
            if not self.training:
                self.button('Next sample', lambda: self.change_sample(1))
                self.button('Random sample', self.random_sample)
        self.columns(diagram, digit, minimum=60, left_width=graph_width)

    def page_evaluation(self) -> None:
        def left() -> None:
            self.section('Evaluation')
            if not self.training:
                self.button('Training set', lambda: self.evaluate('train'))
                self.button('Validation set', lambda: self.evaluate('validation'))
                self.button('Test set', lambda: self.evaluate('test'))
            if self.evaluation:
                result = self.evaluation
                self.line()
                self.section(result['split'] + ' results')
                self.line(f"Accuracy  {result['accuracy']:.2%}", 'class:accent')
                self.line(f"Loss      {result['loss']:.4f}")
                pages = (len(self.dataset.class_names) + 9) // 10
                if pages > 1:
                    self.button('Previous classes', lambda: self.shift_matrix(-1, pages))
                    self.button('Next classes', lambda: self.shift_matrix(1, pages))
        def right() -> None:
            if not self.evaluation:
                self.section('Confusion matrix')
                self.line('Evaluate a dataset to begin.', 'class:muted')
                return
            self.section('Confusion matrix')
            matrix = self.evaluation['confusion_matrix']
            classes = range(self.matrix_page * 10, min((self.matrix_page + 1) * 10, len(matrix)))
            self.line('  ' + ''.join(f'{i:>3}' for i in classes), 'class:muted')
            for index in classes:
                row = matrix[index]
                fragments = [('class:muted', f'  {index:>1} ')]
                for column in classes:
                    value = row[column]
                    style = 'class:muted' if value == 0 else ''
                    if index == column:
                        style = 'class:accent'
                    fragments.append((style, f'{value:>3}'))
                self.main_rows.append(fragments + [('', '\n')])
        self.columns(left, right, minimum=60, left_width=max(23, (self.app.output.get_size().columns - 23) // 3))


    def select_model(self, path: Path) -> None:
        if not self.training:
            self.selected_model = path
            self.editing = None
            self.status = f'Selected {path.name}. Load to use this model.'

    def rename_selected_model(self) -> None:
        if self.training or self.selected_model is None:
            return
        source = self.selected_model
        destination = self.laboratory.rename_model(source, self.edit_text)
        self.selected_model = destination
        if self.model_name == source.name:
            self.model_name = destination.name
        self.editing = None
        self.status = f'Renamed to {destination.name}'
        files = self.model_files()
        page_size = max(1, self.app.output.get_size().rows - 13)
        self.model_page = files.index(destination) // page_size

    @staticmethod
    def file_size(size: int) -> str:
        if size < 1024:
            return f'{size} B'
        if size < 1024 * 1024:
            return f'{size / 1024:.1f} KiB'
        return f'{size / (1024 * 1024):.1f} MiB'

    def page_models(self) -> None:
        files = self.model_files()
        if self.selected_model not in files:
            active = self.models_dir / self.model_name
            self.selected_model = active if active in files else files[0] if files else None
        width = self.app.output.get_size().columns - 20
        left_width = max(28, (width - 3) // 2)
        def details() -> None:
            self.section('Selected model')
            path = self.selected_model
            if path is None:
                self.line('No saved model selected.', 'class:muted')
                return
            text_width = max(12, left_width - 3)
            for part in wrap(path.name, width=text_width)[:2]:
                self.line(part, 'class:accent')
            try:
                info = self.laboratory.model_info(path)
                config, training = info['config'], info['training']
                self.line('Size: ' + self.file_size(info['size']))
                if info.get('dataset') is not None:
                    self.line('Data: ' + info['dataset']['name'], 'class:muted')
                self.line('Saved: ' + info['saved_at'].astimezone().strftime('%Y-%m-%d %H:%M'))
                for part in wrap(' -> '.join(map(str, config.architecture)), width=text_width):
                    self.line(part, 'class:accent')
                epochs = training['epochs']
                label = str(epochs) if epochs is not None else 'unknown'
                self.line('Epochs: ' + label)
                if epochs is None and training['recorded_epochs']:
                    self.line(f"Since import: {training['recorded_epochs']}", 'class:muted')
                if training['best_epoch'] is not None:
                    self.line(f"Best run epoch: {training['best_epoch']}", 'class:muted')
                self.line(f'{config.parameter_count:,} parameters')
                self.line(f'{config.optimizer.upper()} / lr {config.learning_rate:g}')
                accuracy = training['validation_accuracy']
                if accuracy is not None:
                    self.line(f'Validation: {accuracy:.1%}', 'class:accent')
            except (ValueError, OSError, TypeError) as error:
                self.line('Cannot read model info.', 'class:negative')
                for part in wrap(str(error), width=text_width)[:2]:
                    self.line(part, 'class:muted')
            if not self.training:
                self.button('Load selected', lambda: self.load_model(path))
                self.button('Rename selected', lambda: self.start_edit('model_name'))
                if self.editing == 'model_name':
                    self.line('Name: ' + self.edit_text[-max(1, text_width - 6):] + '_', 'class:accent')
                    self.line('Ctrl+A clear / Enter save', 'class:muted')
        def listing() -> None:
            self.section('Saved models')
            if self.training:
                self.line('Actions locked during training.', 'class:muted')
            else:
                self.button('Save current model', self.save_model)
            right_width = max(12, width - left_width - 5)
            active_name = self.model_name
            if len(active_name) > right_width - 8:
                active_name = active_name[:max(1, right_width - 11)] + '...'
            self.line('Active: ' + active_name, 'class:muted')
            page_size = max(1, self.app.output.get_size().rows - 13)
            pages = max(1, (len(files) + page_size - 1) // page_size)
            self.model_page = min(self.model_page, pages - 1)
            self.line(f'{len(files)} files / page {self.model_page + 1}/{pages}', 'class:muted')
            if pages > 1:
                self.button('Previous page', lambda: self.change_model_page(-1, pages))
                self.button('Next page', lambda: self.change_model_page(1, pages))
            for path in files[self.model_page * page_size:(self.model_page + 1) * page_size]:
                marker = '* ' if path == self.selected_model else '  '
                label = path.stem.removeprefix('diane_')
                parts = label.split('_')
                if len(parts) == 3 and list(map(len, parts)) == [8, 6, 6] and all(part.isdigit() for part in parts):
                    date, clock, _ = parts
                    label = f'{date[6:8]}/{date[4:6]} {clock[:2]}:{clock[2:4]}:{clock[4:]}'
                label_width = max(4, width - left_width - 14)
                if len(label) > label_width:
                    label = label[:label_width - 3] + '...'
                if not self.training:
                    self.button(marker + label, lambda p=path: self.select_model(p))
                else:
                    self.line(marker + label)
            if not files:
                self.line('Save a model to begin.', 'class:muted')
        self.columns(details, listing, minimum=60, left_width=left_width)

    def page_settings(self) -> None:
        def left() -> None:
            self.section('Appearance')
            self.line('Black · blue · white')
            self.line('Gray secondary text', 'class:muted')
            self.line()
            self.section('Model')
            if not self.training:
                self.button('Confirm reset' if self.confirm_reset else 'Reset network', self.reset_model)
        def right() -> None:
            self.section('Controls')
            self.line('↑ ↓  Select button')
            self.line('← → / Tab  Switch pane')
            self.line('Enter / Click  Activate')
            self.line('Esc  Menu')
            self.line('Ctrl+C  Cancel or exit')
        self.columns(left, right)


    def class_name(self, index: int | None) -> str:
        return 'drawing' if index is None else self.dataset.class_names[int(index)]

    def show_digit(self, sample: DigitSample, title: bool = True,
                   max_rows: int = 8, max_width: int = 20) -> None:
        if title:
            self.section('Digit' if self.dataset.key in ('digits', 'mnist') else 'Image')
        image = np.asarray(sample.get('image', sample['input'].reshape(self.dataset.image_shape)))
        height, width = image.shape
        if (height, width) == (8, 8) and max_rows >= 8 and max_width >= 20:
            for pixels in image:
                row = [('', '    ')]
                for value in pixels:
                    shade = round(20 + 218 * float(value))
                    row.append((f'bg:#{shade:02x}{shade:02x}{shade:02x}', '  '))
                self.main_rows.append(row + [('', '\n')])
            return
        scale = min(max(1, max_width - 4) / width, max(1, 2 * max_rows) / height, 1.)
        shown_width, shown_height = max(1, round(width * scale)), max(1, round(height * scale))
        shown = np.asarray(Image.fromarray(np.uint8(image * 255)).resize((shown_width, shown_height), Image.Resampling.BOX))
        for y in range(0, shown_height, 2):
            row = [('', '  ')]
            for x in range(shown_width):
                top = int(shown[y, x])
                bottom = int(shown[y + 1, x]) if y + 1 < shown_height else 0
                row.append((f'fg:#{top:02x}{top:02x}{top:02x} bg:#{bottom:02x}{bottom:02x}{bottom:02x}', '\u2580'))
            self.main_rows.append(row + [('', '\n')])

    def show_outputs(self, sample: Probe) -> None:
        self.section('Prediction: ' + self.class_name(sample['prediction']))
        if sample['label'] is not None:
            self.line('Expected: ' + self.class_name(sample['label']), 'class:muted')
        width = self.app.output.get_size().columns - 20
        bar_width = max(3, (width - 3) // 2 - 15)
        ranking = list(range(len(sample['output']))) if len(sample['output']) <= 10 else list(np.argsort(sample['output'])[::-1][:10])
        for index in ranking:
            probability = sample['output'][index]
            style = 'class:accent' if index == sample['prediction'] else 'class:muted'
            label = self.class_name(index)[:10]
            self.line(f'{label:<10} {self.bar(probability, bar_width)} {probability:5.1%}', style)
        if len(ranking) < len(sample['output']):
            self.line(f'Top {len(ranking)} of {len(sample["output"])} classes', 'class:muted')

    def show_network_schema(self, sample: Probe, width: int, height_budget: int = 14) -> None:
        sizes = self.network.architecture
        count = max(1, min(5, (height_budget - 3) // 2))
        detailed = (width - 8) / (len(sizes) - 1) >= 10
        margin = 4 if detailed else 1
        centers = [round(margin + column * (width - 1 - 2 * margin) / (len(sizes) - 1))
                   for column in range(len(sizes))]
        shown = [indices[:count] for indices in sample['node_indices']]
        height = 3 + 2 * max(map(len, shown))
        canvas = [[('class:wire', ' ') for _ in range(width)] for _ in range(height)]

        def put(x: int, y: int, text: str, style: str) -> None:
            for offset, char in enumerate(text):
                if 0 <= x + offset < width and 0 <= y < height:
                    canvas[y][x + offset] = (style, char)

        radius = 3 if detailed else 0
        for layer, edges in enumerate(sample['connections']):
            chosen = []
            for target in shown[layer + 1]:
                incoming = [edge for edge in edges if edge[0] in shown[layer] and edge[1] == target]
                chosen.extend(sorted(incoming, key=lambda edge: abs(edge[2]), reverse=True)[:2])
            for source, target, signal in sorted(chosen, key=lambda edge: abs(edge[2])):
                x0 = centers[layer] + radius + 1
                x1 = centers[layer + 1] - radius - 1
                y0 = 3 + 2 * shown[layer].index(source)
                y1 = 3 + 2 * shown[layer + 1].index(target)
                for x in range(x0, x1 + 1):
                    y = round(y0 + (y1 - y0) * (x - x0) / max(1, x1 - x0))
                    put(x, y, '>' if x == x1 else '-' if y0 == y1 else '.', self.signal_style(signal))
        for layer, indices in enumerate(shown):
            label = 'IN' if layer == 0 else 'OUT' if layer == len(sizes) - 1 else f'H{layer}'
            center = centers[layer]
            if detailed:
                put(center - 3, 0, f'{label}:{sizes[layer]}', 'class:heading')
                activation = 'pixels' if layer == 0 else self.network.activations[layer - 1]
                put(center - 3, 1, activation[:9], 'class:muted')
            else:
                put(center - 1, 0, label, 'class:heading')
                size = str(sizes[layer]) if sizes[layer] < 1000 else f'{sizes[layer] / 1000:.0f}k'
                put(center - 1, 1, size, 'class:muted')
            for row, neuron in enumerate(indices):
                value = sample['layer_values'][layer][neuron]
                selected = layer == len(sizes) - 1 and neuron == sample['prediction']
                if detailed:
                    style = 'class:accent' if selected else 'class:heading'
                    put(center - 3, 3 + 2 * row, f'({neuron:04d})', style)
                    put(center - 3, 4 + 2 * row, f'{value:+.2f}'[:7], 'class:muted')
                else:
                    shade = min(255, 70 + round(185 * min(1., abs(float(value)))))
                    style = 'class:accent' if selected else f'#{shade:02x}{shade:02x}{shade:02x}'
                    put(center, 3 + 2 * row, 'o', style)
        for row in canvas:
            self.main_rows.append(row + [('', '\n')])
        self.line('Sampled neurons / all layers', 'class:muted')

    @staticmethod
    def signal_style(value: float) -> str:
        if value == 0:
            return 'class:wire'
        return 'class:positive' if value > 0 else 'class:negative'


    def show_curves(self) -> None:
        self.section('Learning curves')
        history = self.history
        if not history:
            self.line('  No training history yet.', 'class:muted')
            return
        latest = history[-1]
        self.line(f"Epoch {latest['epoch']} · Train {latest['accuracy']:.1%}")
        self.line(f"Validation {latest['validation_accuracy']:.1%}", 'class:accent')
        curves = [
            ('loss', 'Train loss', ''),
            ('validation_loss', 'Val loss', 'class:accent'),
            ('accuracy', 'Train acc', ''),
            ('validation_accuracy', 'Val acc', 'class:accent'),
        ]
        for key, label, style in curves:
            values = [point[key] for point in history]
            chart_width = max(7, (self.app.output.get_size().columns - 23) // 2 - 20)
            chart = self.sparkline(values, fixed=key.endswith('accuracy'), width=chart_width)
            self.line(f'{label:<10} {chart:<{chart_width}} {values[-1]:.4f}', style)
        self.line('Loss: relative · Acc: 0–1', 'class:muted')


    @staticmethod
    def bar(value: float, width: int) -> str:
        size = round(max(0, min(1, float(value))) * width)
        return '━' * size + '┄' * (width - size)


    @staticmethod
    def sparkline(values: Sequence[float], fixed: bool = False, width: int = 32) -> str:
        series = np.asarray(values, dtype=float)
        if len(series) > width:
            series = series[np.linspace(0, len(series) - 1, width).astype(int)]
        low, high = (0, 1) if fixed else (series.min(), series.max())
        scaled = (series - low) / (high - low) if high > low else np.full_like(series, .5)
        return ''.join('▁▂▃▄▅▆▇█'[min(7, max(0, round(v * 7)))] for v in scaled)
