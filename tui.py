from datetime import datetime
from pathlib import Path
from threading import Thread
from time import monotonic
from textwrap import wrap

import numpy as np
from prompt_toolkit import Application
from prompt_toolkit.data_structures import Point
from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import Layout, HSplit, VSplit, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.mouse_events import MouseEventType
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth


class DianeTUI:
    PAGES = ('Overview', 'Training', 'Inference', 'Network', 'Evaluation', 'Models', 'Settings', 'Exit')
    STYLE = Style.from_dict({
        '': 'bg:#000000 #dddddd',
        'accent': '#60a5fa bold',
        'muted': '#818181',
        'line': '#3b3b3b',
        'heading': '#eeeeee bold',
        'selected': 'bg:#18334e #a9d2ff bold',
        'button': '#eeeeee',
        'pixel0': '#333333', 'pixel1': '#777777', 'pixel2': '#aaaaaa', 'pixel3': '#eeeeee',
    })

    def __init__(self, network, dataset, root, *, input=None, output=None):
        self.network = network
        self.dataset = dataset
        self.root = Path(root)
        self.weights_dir = self.root / 'weights'
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        self.page = 'Overview'
        self.menu_index = 0
        self.action_index = 0
        self.scroll_row = None
        self.zone = 'menu'
        self.editing = None
        self.edit_text = ''
        self.settings = {'epochs': 100, 'rate': network.learning_rate, 'batch': 32, 'patience': 15, 'autosave': True}
        self.split = 'test'
        self.sample_index = 0
        self.sample = None
        self.evaluation = None
        self.history = []
        self.training = False
        self.status = 'Ready'
        self.progress = 0
        self.eta = 0
        self.best_epoch = None
        self.last_duration = None
        self.model_index = 0
        self.model_page = 0
        self.model_name = 'Unsaved model'
        self.confirm_reset = False
        self.menu_rows = []
        self.main_rows = []
        self.actions = []
        self.action_rows = []
        self.keys = self.bindings()
        self.menu_control = FormattedTextControl(self.render_menu, focusable=True, show_cursor=False, get_cursor_position=lambda: Point(0, self.menu_index + 2))
        self.main_control = FormattedTextControl(self.render_main, focusable=True, show_cursor=False, get_cursor_position=self.main_cursor)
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
        self.app = Application(layout=layout, key_bindings=self.keys, style=self.STYLE, full_screen=True, mouse_support=True, input=input, output=output)
        self.inspect_sample()

    def run(self):
        self.app.run()

    def invalidate(self):
        self.app.invalidate()

    def bindings(self):
        keys = KeyBindings()
        normal = Condition(lambda: self.editing is None)
        editing = Condition(lambda: self.editing is not None)

        @keys.add('up', filter=normal)
        def up(event):
            self.move(-1)

        @keys.add('down', filter=normal)
        def down(event):
            self.move(1)

        @keys.add('left', filter=normal)
        def left(event):
            self.focus('menu')

        @keys.add('right', filter=normal)
        def right(event):
            self.focus('main')

        @keys.add('tab', filter=normal)
        @keys.add('s-tab', filter=normal)
        def tab(event):
            self.focus('main' if self.zone == 'menu' else 'menu')

        @keys.add('pagedown', filter=normal)
        def page_down(event):
            self.scroll(1)

        @keys.add('pageup', filter=normal)
        def page_up(event):
            self.scroll(-1)

        @keys.add('enter', filter=normal)
        def enter(event):
            if self.zone == 'menu':
                self.select_page(self.menu_index)
            else:
                self.activate(self.action_index)

        @keys.add('escape', filter=normal)
        def escape(event):
            self.focus('menu')

        @keys.add('c-c')
        def cancel(event):
            if self.training:
                self.cancel_training()
            elif self.editing is not None:
                self.editing = None
            else:
                self.app.exit()

        @keys.add('escape', filter=editing)
        def abort_edit(event):
            self.editing = None
            self.status = 'Edit cancelled'

        @keys.add('backspace', filter=editing)
        def backspace(event):
            self.edit_text = self.edit_text[:-1]

        @keys.add('enter', filter=editing)
        def commit(event):
            self.finish_edit()

        @keys.add(Keys.Any, filter=editing)
        def type_value(event):
            if event.data and all(character.isdigit() or character in '.-+' for character in event.data):
                self.edit_text += event.data

        return keys

    def focus(self, zone):
        self.zone = zone
        self.app.layout.focus(self.menu_control if zone == 'menu' else self.main_control)
        self.invalidate()

    def scroll(self, direction):
        self.focus('main')
        self.build_page()
        start = self.main_cursor().y
        self.scroll_row = max(0, min(len(self.main_rows) - 1, start + direction * max(1, self.app.output.get_size().rows - 9)))
        self.invalidate()

    def move(self, offset):
        self.scroll_row = None
        if self.zone == 'menu':
            self.menu_index = (self.menu_index + offset) % len(self.PAGES)
        else:
            self.build_page()
            if self.actions:
                self.action_index = (self.action_index + offset) % len(self.actions)
        self.invalidate()

    def select_page(self, index):
        page = self.PAGES[index]
        if page == 'Exit':
            if self.training:
                self.status = 'Cancel training before exiting.'
                self.invalidate()
                return
            self.app.exit()
            return
        self.menu_index = index
        self.page = page
        self.action_index = 0
        self.scroll_row = None
        self.model_page = 0
        self.editing = None
        self.confirm_reset = False
        self.focus('main')

    def open_page(self, name):
        self.select_page(self.PAGES.index(name))

    def activate(self, index):
        self.scroll_row = None
        self.build_page()
        if 0 <= index < len(self.actions):
            self.action_index = index
            try:
                self.actions[index]()
            except Exception as error:
                self.status = f'Error: {error}'
        self.invalidate()

    def mouse_action(self, callback):
        def handler(event):
            if event.event_type == MouseEventType.MOUSE_UP:
                callback()
                self.invalidate()
            return None
        return handler

    def render_header(self):
        return [('class:accent', '  ◈  D I A N E'), ('class:muted', '   /   Neural Network Laboratory\n'),
                ('class:muted', '  v1.3.3  ·  NumPy  ·  Digits 8×8'), ('class:heading', f'   /   {self.page.upper()}')]

    def render_footer(self):
        message = 'TRAINING  ·  Ctrl+C cancels' if self.training else self.status
        hint = 'Type a value  ·  Enter confirm  ·  Esc cancel' if self.editing else '↑↓ Move  ←→/Tab Pane  Enter Select  Mouse Click  Esc Menu'
        return [('class:accent', '  › '), ('', message[:max(1, self.app.output.get_size().columns - 5)] + '\n'), ('class:muted', '  ' + hint)]

    def render_menu(self):
        result = [('class:muted', '\n  WORKSPACE\n')]
        for index, name in enumerate(self.PAGES):
            selected = self.zone == 'menu' and index == self.menu_index
            prefix = '›' if name == self.page or selected else ' '
            style = 'class:selected' if selected else 'class:accent' if name == self.page else 'class:button'
            result.append((style, f' {prefix} {name:<15}', self.mouse_action(lambda i=index: self.select_page(i))))
            result.append(('', '\n'))
        return result

    def line(self, text='', style=''):
        self.main_rows.append([(style, '  ' + str(text) + '\n')])

    def section(self, name):
        self.line('┌─ ' + name.upper(), 'class:muted')

    def button(self, label, callback):
        index = len(self.actions)
        self.actions.append(callback)
        self.action_rows.append(len(self.main_rows))
        selected = self.zone == 'main' and index == self.action_index
        style = 'class:selected' if selected else 'class:button'
        prefix = '›' if selected else ' '
        self.main_rows.append([(style, f'  {prefix} [ {label} ] ', self.mouse_action(lambda i=index: self.click_action(i))), ('', '\n')])

    def click_action(self, index):
        self.focus('main')
        self.activate(index)

    def main_cursor(self):
        if self.zone == 'main' and self.scroll_row is not None:
            return Point(0, min(self.scroll_row, max(0, len(self.main_rows) - 1)))
        if self.zone == 'main' and self.action_rows:
            return Point(0, self.action_rows[min(self.action_index, len(self.action_rows) - 1)])
        return Point(0, 0)

    def render_main(self):
        self.build_page()
        return [fragment for row in self.main_rows for fragment in row]

    def build_page(self):
        self.main_rows = []
        self.actions = []
        self.action_rows = []
        getattr(self, 'page_' + self.page.lower())()
        if self.actions:
            self.action_index = min(self.action_index, len(self.actions) - 1)

    def columns(self, left, right, minimum=60, left_width=None):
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
    def fit_row(fragments, width):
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

    def page_overview(self):
        def left():
            self.section('Quick actions')
            self.button('Train network', lambda: self.open_page('Training'))
            self.button('Random inference', self.random_inference)
            self.button('Inspect network', lambda: self.open_page('Network'))
            self.button('Evaluate model', lambda: self.open_page('Evaluation'))
            self.button('Saved models', lambda: self.open_page('Models'))
            self.line()
            self.section('Model')
            self.line('64 → 16 → 10', 'class:accent')
            self.line('Input / Hidden / Output', 'class:muted')
            self.line('1,210 parameters')
            self.line('1,184 weights · 26 biases', 'class:muted')
            for part in wrap(self.model_name, width=max(16, (self.app.output.get_size().columns - 23) // 2 - 2)):
                self.line(part, 'class:muted')
        def right():
            data = self.dataset.summary()
            self.section('Dataset')
            self.line(f"{data['total']} handwritten images")
            self.line(f"Train {data['train']} · Val {data['validation']}")
            self.line(f"Test {data['test']}")
            self.line()
            self.show_curves()
        self.columns(left, right)

    def page_training(self):
        def left():
            self.section('Configuration')
            if self.training:
                self.line('Configuration locked.', 'class:muted')
                self.button('Cancel training', self.cancel_training)
            else:
                for key, label in [('epochs', 'Epochs'), ('rate', 'Learning rate'), ('batch', 'Batch size'), ('patience', 'Patience')]:
                    value = self.edit_text + '▏' if self.editing == key else self.settings[key]
                    self.button(f'{label}: {value}', lambda k=key: self.start_edit(k))
                self.line('Patience 0 = disabled', 'class:muted')
                self.button('Autosave: ' + ('ON' if self.settings['autosave'] else 'OFF'), self.toggle_autosave)
                self.button('Start training', self.start_training)
            self.line()
            self.section('Progress')
            self.line(f'{self.bar(self.progress, max(10, (self.app.output.get_size().columns - 23) // 2 - 11))} {self.progress:6.1%}', 'class:accent')
            self.line(f'ETA {self.eta:.1f}s')
            self.line(f'Best epoch {self.best_epoch or "—"}')
        def right():
            self.show_curves()
            if self.sample:
                self.line()
                self.section('Live probe' if self.training else 'Last sample')
                self.line(f"Predicted {self.sample['prediction']} · Expected {self.sample['label']}")
                self.line(f"Confidence {self.sample['confidence']:.1%}", 'class:accent')
                self.show_digit(self.sample, title=False, compact=True)
        self.columns(left, right)

    def page_inference(self):
        def left():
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
        def right():
            if self.sample:
                self.show_outputs(self.sample)
                self.line()
                self.button('Explore network', lambda: self.open_page('Network'))
        self.columns(left, right, minimum=58, left_width=max(26, (self.app.output.get_size().columns - 23) * 2 // 5))

    def page_network(self):
        sample = self.sample
        if not sample:
            self.line('No sample available.')
            return
        content_width = self.app.output.get_size().columns - 20
        compact_mode = content_width <= 60

        if compact_mode:
            self.section('Neural network')
            self.line(f"Predicted {sample['prediction']} · Expected {sample['label']}", 'class:accent')
            self.line(f"Confidence {sample['confidence']:.2%}", 'class:muted')
            self.show_network_schema(sample)
            self.section('Top contributions')
            for neuron, contribution in sample['contributions'][:3]:
                style = 'class:accent' if contribution > 0 else 'class:muted'
                self.line(f'H{neuron:02d} {contribution:+6.3f}', style)
            if not self.training:
                self.button('Random', self.random_sample)
                self.button('Next', lambda: self.change_sample(1))
            return

        def left():
            self.section('Neural network')
            self.line(f"Predicted {sample['prediction']} · Expected {sample['label']}", 'class:accent')
            self.line(f"Confidence {sample['confidence']:.2%} · Full path view", 'class:muted')
            self.line('Brightest pixels = input nodes', 'class:muted')
            self.line('Top contributors = hidden nodes', 'class:muted')
            self.line()
            self.show_network_schema(sample)

        def right():
            self.section('Digit')
            self.show_digit(sample, title=False, compact=True)
            self.line()
            self.section('Top contributions')
            narrow = self.app.output.get_size().columns <= 90
            contribution_width = 8 if narrow else max(8, (self.app.output.get_size().columns - 23) // 3 - 18)
            contribution_count = 4 if narrow else len(sample['contributions'])
            for neuron, contribution in sample['contributions'][:contribution_count]:
                style = 'class:accent' if contribution > 0 else 'class:muted'
                line = f'H{neuron:02d} {contribution:+6.3f} {self.bar(abs(contribution) / max(sample["max_contribution"], 1e-12), contribution_width)}'
                self.line(line, style)
            self.line(f'Bias  {sample["output_bias"]:+.3f}')
            self.line(f'Logit {sample["logits"][sample["prediction"]]:+.3f}')
            self.line('Act × weight', 'class:muted')
            if not self.training:
                self.line()
                self.button('Random' if narrow else 'Random sample', self.random_sample)
                self.button('Next' if narrow else 'Next sample', lambda: self.change_sample(1))

        self.columns(left, right, minimum=61, left_width=max(42, (self.app.output.get_size().columns - 23) * 2 // 3))

    def page_evaluation(self):
        def left():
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
        def right():
            if not self.evaluation:
                self.section('Confusion matrix')
                self.line('Evaluate a dataset to begin.', 'class:muted')
                return
            self.section('Actual ↓ / Predicted →')
            self.line('  ' + ''.join(f'{i:>3}' for i in range(10)), 'class:muted')
            for index, row in enumerate(self.evaluation['confusion_matrix']):
                fragments = [('class:muted', f'  {index:>1} ')]
                for column, value in enumerate(row):
                    fragments.append(('class:accent' if index == column else 'class:muted' if value == 0 else '', f'{value:>3}'))
            self.main_rows.append(fragments + [('', '\n')])
        self.columns(left, right, minimum=60, left_width=max(23, (self.app.output.get_size().columns - 23) // 3))

    def page_models(self):
        self.section('Model storage')
        self.line(f'Active: {self.model_name}')
        if self.training:
            self.line('Model actions locked during training.', 'class:muted')
            return
        self.button('Save current model', self.save_model)
        files = self.model_files()
        page_size = max(1, self.app.output.get_size().rows - 13)
        pages = max(1, (len(files) + page_size - 1) // page_size)
        self.model_page = min(self.model_page, pages - 1)
        self.line(f'Models: {len(files)} · Page {self.model_page + 1}/{pages}', 'class:muted')
        if pages > 1:
            self.button('Previous page', lambda: self.change_model_page(-1, pages))
            self.button('Next page', lambda: self.change_model_page(1, pages))
        for path in files[self.model_page * page_size:(self.model_page + 1) * page_size]:
            self.button('Load ' + path.name, lambda p=path: self.load_model(p))
        if not files:
            self.line('No saved models.', 'class:muted')

    def change_model_page(self, delta, pages):
        self.model_page = (self.model_page + delta) % pages

    def page_settings(self):
        def left():
            self.section('Appearance')
            self.line('Black · blue · white')
            self.line('Gray secondary text', 'class:muted')
            self.line()
            self.section('Model')
            if not self.training:
                self.button('Confirm reset' if self.confirm_reset else 'Reset network', self.reset_model)
        def right():
            self.section('Controls')
            self.line('↑ ↓  Select button')
            self.line('← → / Tab  Switch pane')
            self.line('Enter / Click  Activate')
            self.line('Esc  Menu')
            self.line('Ctrl+C  Cancel or exit')
        self.columns(left, right)

    def show_digit(self, sample, title=True, compact=False):
        if title:
            self.section('Digit')
        pixels = sample['input'].reshape(8, 8)
        if compact:
            shades = ('#161616', '#777777', '#aaaaaa', '#eeeeee')
            for upper, lower in zip(pixels[::2], pixels[1::2]):
                row = [('', '    ')]
                for top, bottom in zip(upper, lower):
                    fg = shades[min(3, int(top * 4))]
                    bg = shades[min(3, int(bottom * 4))]
                    row.append((f'{fg} bg:{bg}', '▀▀'))
                self.main_rows.append(row + [('', '\n')])
            return
        for row in pixels:
            self.main_rows.append([('', '    ')] + [(f'class:pixel{min(3, int(v * 4))}', '██' if v > .05 else '··') for v in row] + [('', '\n')])

    def show_outputs(self, sample):
        self.section(f"Predicted {sample['prediction']} · expected {sample['label']}")
        width = self.app.output.get_size().columns - 20
        left_width = max(26, (width - 3) * 2 // 5)
        bar_width = max(8, width - left_width - 3 - 14) if width >= 58 else min(32, max(8, width - 14))
        for digit, probability in enumerate(sample['output']):
            self.line(f'  {digit} {self.bar(probability, bar_width)} {probability:6.2%}', 'class:accent' if digit == sample['prediction'] else 'class:muted')

    def show_network_schema(self, sample):
        hidden = sample['hidden_activations'][0]
        predicted = sample['prediction']
        output_values = sample['output']
        width = self.app.output.get_size().columns - 20
        compact_mode = width <= 60
        display_count = 4 if compact_mode else 6 if width <= 80 else 8
        output_order = np.argsort(output_values)[::-1]
        output_slots = [int(index) for index in output_order[:display_count]]
        hidden_weighted = hidden * self.network.weights[-1][:, predicted]
        hidden_order = np.argsort(np.abs(hidden_weighted))[::-1]
        hidden_slots = [int(index) for index in hidden_order[:display_count]]
        active_pixels = np.argsort(sample['input'])[::-1]
        pixel_slots = [int(index) for index in active_pixels[:display_count]]
        diagram_width = max(30, min(72, width - max(18, width // 3) - 3))
        group_width = max(6, (diagram_width - 8) // 3)
        left_gap = ' ' * max(1, group_width - 7)
        mid_gap = ' ' * max(1, group_width - 7)
        self.line('  INPUT' + ' ' * max(1, group_width - 5) + 'HIDDEN' + ' ' * max(1, group_width - 6) + 'OUTPUT', 'class:muted')
        self.line('  pixels'.ljust(group_width + 2) + ' neurons'.ljust(group_width + 2) + ' logits', 'class:muted')
        for row in range(display_count):
            pixel_index = pixel_slots[row]
            pixel_value = float(sample['input'][pixel_index])
            pr = pixel_index // 8
            pc = pixel_index % 8
            hidden_index = hidden_slots[row]
            hidden_value = float(hidden[hidden_index])
            hidden_contribution = float(hidden_weighted[hidden_index])
            output_index = output_slots[row]
            output_value = float(output_values[output_index])
            pixel_style = 'class:accent' if pixel_value >= 0.5 else 'class:muted'
            hidden_style = 'class:accent' if hidden_contribution >= 0 else 'class:muted'
            output_style = 'class:accent' if output_index == predicted else 'class:muted'
            pixel_text = f'P{pr}{pc}{"◉" if pixel_value >= 0.5 else "●" if pixel_value >= 0.2 else "○"}'
            hidden_text = f'H{hidden_index:02d}{"◉" if hidden_value >= 0.66 else "●" if hidden_value >= 0.33 else "○"}'
            output_text = f'{output_index}{"◉" if output_index == predicted else "●" if output_value >= 0.1 else "○"}'
            connector_a = '──╲' if row < display_count // 2 else '──╱' if row == display_count - 1 else '──┼'
            connector_b = '══╲' if output_index == predicted else '──╱' if row < display_count // 2 else '──╲' if row == display_count - 1 else '──┼'
            fragments = [
                ('', '  '),
                (pixel_style, pixel_text),
                ('class:line', connector_a + left_gap),
                (hidden_style, hidden_text),
                ('class:line', connector_b + mid_gap),
                (output_style, output_text),
                ('', f' {output_value:5.1%}'),
            ]
            self.main_rows.append(fragments + [('', '\n')])
        if compact_mode:
            top_outputs = ' '.join(f'{digit}:{output_values[digit]:.0%}' for digit in output_order[:4])
            self.line('  top ' + top_outputs, 'class:muted')
            self.line('  ◉ high  ● mid  ○ low', 'class:muted')
            self.line('  Dominant routes', 'class:muted')
            return
        output_lines = [f'{digit}:{probability:4.0%}' for digit, probability in enumerate(output_values)]
        self.line('  out ' + ' '.join(output_lines[:5]), 'class:muted')
        self.line('      ' + ' '.join(output_lines[5:]), 'class:muted')
        self.line('  ◉ strong  ● mid  ○ low', 'class:muted')
        self.line('  Dominant routes toward the current prediction.', 'class:muted')

    def show_curves(self):
        self.section('Learning curves')
        history = self.history
        if not history:
            self.line('  No training history yet.', 'class:muted')
            return
        latest = history[-1]
        self.line(f"Epoch {latest['epoch']} · Train {latest['accuracy']:.1%}")
        self.line(f"Validation {latest['validation_accuracy']:.1%}", 'class:accent')
        for key, label, style in [('loss', 'Train loss', ''), ('validation_loss', 'Val loss', 'class:accent'), ('accuracy', 'Train acc', ''), ('validation_accuracy', 'Val acc', 'class:accent')]:
            values = [point[key] for point in history]
            chart_width = max(7, (self.app.output.get_size().columns - 23) // 2 - 20)
            chart = self.sparkline(values, fixed=key.endswith('accuracy'), width=chart_width)
            self.line(f'{label:<10} {chart:<{chart_width}} {values[-1]:.4f}', style)
        self.line('Loss: relative · Acc: 0–1', 'class:muted')

    @staticmethod
    def bar(value, width):
        size = round(max(0, min(1, float(value))) * width)
        return '━' * size + '┄' * (width - size)

    @staticmethod
    def sparkline(values, fixed=False, width=32):
        series = np.asarray(values, dtype=float)
        if len(series) > width:
            series = series[np.linspace(0, len(series) - 1, width).astype(int)]
        low, high = (0, 1) if fixed else (series.min(), series.max())
        scaled = (series - low) / (high - low) if high > low else np.full_like(series, .5)
        return ''.join('▁▂▃▄▅▆▇█'[min(7, max(0, round(v * 7)))] for v in scaled)

    def start_edit(self, key):
        self.editing = key
        self.edit_text = str(self.sample_index if key == 'index' else self.settings[key])
        self.status = 'Editing value; Backspace to change.'

    def finish_edit(self):
        key = self.editing
        try:
            value = float(self.edit_text) if key == 'rate' else int(self.edit_text)
            if key == 'index':
                if not 0 <= value < len(self.dataset.get_split(self.split)):
                    raise ValueError('Index out of range.')
                self.sample_index = value
                self.inspect_sample()
            else:
                if not np.isfinite(value) or value < (0 if key == 'patience' else 1 if key != 'rate' else 1e-12):
                    raise ValueError('Invalid value.')
                self.settings[key] = value
            self.editing = None
            self.status = 'Value updated.'
        except ValueError as error:
            self.status = f'Invalid value: {error}'

    def toggle_autosave(self):
        self.settings['autosave'] = not self.settings['autosave']

    def cycle_split(self):
        splits = ('test', 'validation', 'train')
        self.split = splits[(splits.index(self.split) + 1) % len(splits)]
        self.sample_index = 0
        self.inspect_sample()

    def change_sample(self, delta):
        self.sample_index = (self.sample_index + delta) % len(self.dataset.get_split(self.split))
        self.inspect_sample()

    def random_sample(self):
        self.sample_index = int(np.random.default_rng().integers(len(self.dataset.get_split(self.split))))
        self.inspect_sample()

    def random_inference(self):
        self.open_page('Inference')
        if not self.training:
            self.random_sample()

    def probe(self, split, index):
        sample = self.dataset.sample(split, index)
        with self.network._lock:
            details = self.network.forward_details(sample['input'])
            predicted = details['prediction']
            values = details['hidden_activations'][-1] * self.network.weights[-1][:, predicted]
            order = np.argsort(np.abs(values))[::-1][:5]
            return {**sample, **details, 'contributions': [(int(i), float(values[i])) for i in order], 'max_contribution': float(np.max(np.abs(values))), 'output_bias': float(self.network.biases[-1][predicted])}

    def inspect_sample(self):
        if not self.training:
            self.sample = self.probe(self.split, self.sample_index)
            self.status = f'{self.split} sample {self.sample_index} · predicted {self.sample["prediction"]}'

    def start_training(self):
        if self.training:
            return
        self.editing = None
        settings = self.settings.copy()
        self.network.learning_rate = settings['rate']
        self.network.cancel_training = False
        self.training = True
        self.history = []
        self.progress = 0
        self.eta = 0
        self.best_epoch = None
        self.evaluation = None
        self.model_name = 'Unsaved model'
        self.status = 'Training started'
        self.worker = Thread(target=self.train_worker, args=(settings,), daemon=True)
        self.worker.start()
        self.invalidate()

    def train_worker(self, settings):
        started = monotonic()
        last_refresh = 0.0

        def callback(progress, epoch, total, eta, metrics):
            nonlocal last_refresh
            self.history = self.history + [metrics]
            self.progress = progress
            self.eta = eta
            self.best_epoch = self.network.best_epoch
            now = monotonic()
            if now - last_refresh >= 0.08 or epoch == total:
                self.sample = self.probe('validation', 0)
                self.invalidate()
                last_refresh = now

        try:
            completed = self.network.train_network(self.dataset.training, settings['epochs'], callback, validation_data=self.dataset.validation, batch_size=settings['batch'], patience=settings['patience'] or None)
            self.last_duration = monotonic() - started
            self.eta = 0
            if completed:
                self.progress = 1
                self.status = f'Training complete · {len(self.history)} epochs · {self.last_duration:.2f}s'
                if self.network.stopped_early:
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

    def cancel_training(self):
        self.network.cancel_training = True
        self.status = 'Cancellation requested'
        self.invalidate()

    def evaluate(self, split):
        if not self.training:
            result = self.network.evaluate(self.dataset.get_split(split), include_confusion=True)
            self.evaluation = {'split': split, **result}
            self.status = f'{split} accuracy: {result["accuracy"]:.2%}'

    def model_files(self):
        return sorted(self.weights_dir.glob('*.json'), reverse=True)

    def write_model(self):
        name = datetime.now().strftime('diane_%Y%m%d_%H%M%S_%f.json')
        self.network.save_weights(self.weights_dir / name)
        self.model_name = name
        return name

    def save_model(self):
        if not self.training:
            self.status = f'Saved {self.write_model()}'

    def load_model(self, path):
        if not self.training:
            self.network.load_weights(path)
            self.model_name = path.name
            self.history = []
            self.progress = 0
            self.best_epoch = None
            self.evaluation = None
            self.inspect_sample()
            self.status = f'Loaded {path.name}'

    def reset_model(self):
        if self.training:
            return
        if not self.confirm_reset:
            self.confirm_reset = True
            self.status = 'Select Confirm reset to discard current weights.'
            return
        self.network.setup_network()
        self.network.history = []
        self.network.best_epoch = None
        self.history = []
        self.best_epoch = None
        self.progress = 0
        self.evaluation = None
        self.model_name = 'Unsaved model'
        self.confirm_reset = False
        self.inspect_sample()
        self.status = 'Network reset.'
