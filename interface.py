import queue
import random
import threading
import time
from datetime import datetime
from pathlib import Path
from tkinter import Canvas, messagebox
from uuid import uuid4

import customtkinter as ctk
import numpy as np

from network import NeuralNetwork


class Interface(ctk.CTk):
    CURRENT_MODEL = 'Current network'
    NO_FILES = 'No files available'
    ACCENT = '#226622'
    HOVER = '#335533'

    def __init__(self, network, base_dir, **kwargs):
        super().__init__(**kwargs)
        self.network = network
        self.base_dir = Path(base_dir)
        self.training_dir = self.base_dir / 'data' / 'training'
        self.testing_dir = self.base_dir / 'data' / 'testing'
        self.weights_dir = self.base_dir / 'weights'
        self.events = queue.SimpleQueue()
        self.training = False
        self.worker = None
        self.poll_id = None
        self.closing = False

        self.title('Diane・1 — v1.1.0')
        icon = self.base_dir / 'assets' / 'diane-1_dark.ico'
        if self.tk.call('tk', 'windowingsystem') == 'win32' and icon.is_file():
            self.iconbitmap(str(icon))
        self.geometry('1020x560')
        self.minsize(900, 520)
        self.protocol('WM_DELETE_WINDOW', self.close)
        self.grid_columnconfigure((0, 1), weight=1, uniform='main')
        self.grid_rowconfigure(0, weight=1)

        self.build_widgets()
        self.refresh_files()
        self.toggle_index()
        self.draw_digit(np.zeros(64))
        self.poll_id = self.after(50, self.poll_events)

    def build_widgets(self):
        left = ctk.CTkFrame(self, fg_color='transparent')
        left.grid(row=0, column=0, sticky='nsew', padx=(10, 5), pady=10)
        left.grid_rowconfigure(1, weight=1)
        left.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(left, text='Input image', font=('', 16, 'bold')).grid(
            row=0, column=0, sticky='w', padx=8, pady=(0, 8)
        )
        self.digit_canvas = Canvas(left, bg='#1d1d1d', highlightthickness=0)
        self.digit_canvas.grid(row=1, column=0, sticky='nsew')
        self.sample = np.zeros(64)
        self.digit_canvas.bind('<Configure>', lambda event: self.draw_digit(self.sample))

        self.tabs = ctk.CTkTabview(
            self, segmented_button_selected_color=self.ACCENT,
            segmented_button_selected_hover_color=self.HOVER
        )
        self.tabs.grid(row=0, column=1, sticky='nsew', padx=(5, 10), pady=10)
        self.build_training_tab(self.tabs.add('Training'))
        self.build_testing_tab(self.tabs.add('Testing'))

    def build_training_tab(self, tab):
        ctk.CTkLabel(tab, text='Training', font=('', 18, 'bold')).pack(
            anchor='w', padx=12, pady=(12, 8)
        )
        ctk.CTkLabel(tab, text='Training dataset').pack(anchor='w', padx=12)
        self.train_file_menu = ctk.CTkOptionMenu(tab, values=[self.NO_FILES], height=36)
        self.train_file_menu.pack(fill='x', padx=12, pady=(4, 12))

        ctk.CTkLabel(tab, text='Epochs').pack(anchor='w', padx=12)
        self.epochs_entry = ctk.CTkEntry(tab, height=36)
        self.epochs_entry.insert(0, '10000')
        self.epochs_entry.pack(fill='x', padx=12, pady=(4, 12))

        self.save_weights_check = ctk.CTkCheckBox(
            tab, text='Save model after training', fg_color=self.ACCENT, hover_color=self.HOVER
        )
        self.save_weights_check.select()
        self.save_weights_check.pack(anchor='w', padx=12, pady=8)

        bottom = ctk.CTkFrame(tab)
        bottom.pack(side='bottom', fill='x', padx=8, pady=8)
        self.training_status = ctk.CTkLabel(bottom, text='Ready', anchor='w', wraplength=380)
        self.training_status.pack(fill='x', padx=12, pady=(10, 2))
        self.training_info = ctk.CTkLabel(bottom, text='0%  |  ETA: —', anchor='w')
        self.training_info.pack(fill='x', padx=12)
        self.training_progress = ctk.CTkProgressBar(bottom, progress_color=self.ACCENT)
        self.training_progress.set(0)
        self.training_progress.pack(fill='x', padx=12, pady=10)
        self.train_button = ctk.CTkButton(
            bottom, text='Train network', height=38, fg_color=self.ACCENT,
            hover_color=self.HOVER, command=self.start_training
        )
        self.train_button.pack(fill='x', padx=12, pady=(0, 12))

    def build_testing_tab(self, tab):
        ctk.CTkLabel(tab, text='Testing', font=('', 18, 'bold')).pack(
            anchor='w', padx=12, pady=(12, 8)
        )
        self.model_menu = ctk.CTkOptionMenu(tab, values=[self.CURRENT_MODEL], height=34)
        self.model_menu.pack(fill='x', padx=12, pady=4)
        self.test_file_menu = ctk.CTkOptionMenu(tab, values=[self.NO_FILES], height=34)
        self.test_file_menu.pack(fill='x', padx=12, pady=4)

        controls = ctk.CTkFrame(tab, fg_color='transparent')
        controls.pack(fill='x', padx=12, pady=6)
        self.random_check = ctk.CTkCheckBox(
            controls, text='Random index', fg_color=self.ACCENT,
            hover_color=self.HOVER, command=self.toggle_index
        )
        self.random_check.select()
        self.random_check.pack(side='left')
        self.index_entry = ctk.CTkEntry(controls, placeholder_text='Index', width=90)
        self.index_entry.pack(side='right')

        self.test_button = ctk.CTkButton(
            tab, text='Test network', height=34, fg_color=self.ACCENT,
            hover_color=self.HOVER, command=self.test_network
        )
        self.test_button.pack(fill='x', padx=12, pady=4)

        results = ctk.CTkFrame(tab)
        results.pack(fill='x', padx=12, pady=6)
        results.grid_columnconfigure((0, 1), weight=1)
        ctk.CTkLabel(results, text='Predicted').grid(row=0, column=0, pady=(4, 0))
        ctk.CTkLabel(results, text='Expected').grid(row=0, column=1, pady=(4, 0))
        self.predicted_value = ctk.CTkLabel(results, text='—', font=('', 32, 'bold'))
        self.predicted_value.grid(row=1, column=0)
        self.expected_value = ctk.CTkLabel(results, text='—', font=('', 32, 'bold'))
        self.expected_value.grid(row=1, column=1)
        self.index_label = ctk.CTkLabel(tab, text='Index: —', anchor='w')
        self.index_label.pack(fill='x', padx=12)

        probabilities = ctk.CTkScrollableFrame(tab, label_text='Class probabilities')
        probabilities.pack(fill='both', expand=True, padx=12, pady=(4, 8))
        probabilities.grid_columnconfigure(1, weight=1)
        self.probability_rows = []
        for digit in range(self.network.architecture[-1]):
            ctk.CTkLabel(probabilities, text=str(digit), width=20).grid(row=digit, column=0)
            bar = ctk.CTkProgressBar(probabilities, progress_color=self.ACCENT)
            bar.grid(row=digit, column=1, sticky='ew', padx=8, pady=5)
            bar.set(0)
            label = ctk.CTkLabel(probabilities, text='—', width=65)
            label.grid(row=digit, column=2)
            self.probability_rows.append((bar, label))

    def refresh_files(self):
        self.set_menu_files(self.train_file_menu, self.training_dir)
        self.set_menu_files(self.test_file_menu, self.testing_dir)
        self.set_menu_files(self.model_menu, self.weights_dir, [self.CURRENT_MODEL])

    def set_menu_files(self, menu, directory, prefix=None):
        values = list(prefix or []) + sorted(path.name for path in directory.glob('*.json'))
        values = values or [self.NO_FILES]
        previous = menu.get()
        menu.configure(values=values)
        menu.set(previous if previous in values else values[0])

    def toggle_index(self):
        disabled = self.training or bool(self.random_check.get())
        self.index_entry.configure(state='disabled' if disabled else 'normal')

    def set_training_state(self, active):
        self.training = active
        state = 'disabled' if active else 'normal'
        for widget in (
            self.train_file_menu, self.epochs_entry, self.save_weights_check,
            self.model_menu, self.test_file_menu, self.random_check, self.test_button
        ):
            widget.configure(state=state)
        self.toggle_index()
        self.train_button.configure(
            state='normal', text='Cancel' if active else 'Train network',
            command=self.cancel_training if active else self.start_training
        )

    def start_training(self):
        if self.training:
            return
        try:
            epochs = int(self.epochs_entry.get().replace(' ', ''))
            if epochs <= 0:
                raise ValueError('Epochs must be a positive integer.')
            filename = self.train_file_menu.get()
            if filename == self.NO_FILES:
                raise ValueError('No training dataset available.')
        except ValueError as error:
            messagebox.showerror('Invalid training settings', str(error), parent=self)
            return

        dataset = self.training_dir / filename
        save_model = bool(self.save_weights_check.get())
        self.network.cancel_training = False
        self.training_progress.set(0)
        self.training_info.configure(text='0%  |  ETA: —')
        self.training_status.configure(text='Loading dataset...')
        self.set_training_state(True)
        self.worker = threading.Thread(
            target=self.train_worker, args=(dataset, epochs, save_model), daemon=True
        )
        self.worker.start()

    def train_worker(self, dataset, epochs, save_model):
        last_update = 0.0

        def report(progress, epoch, total, eta, metrics):
            nonlocal last_update
            now = time.monotonic()
            if now - last_update >= 0.1 or epoch == total:
                self.events.put(('progress', (progress, epoch, total, eta, metrics['loss'])))
                last_update = now

        try:
            samples, _, _ = self.network.load_training_data(dataset)
            completed = self.network.train_network(samples, epochs, report)
            saved_path = None
            if completed and save_model and not self.network.cancel_training:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                name = f'{timestamp}_{epochs}epochs_{uuid4().hex[:8]}.json'
                saved_path = self.weights_dir / name
                self.network.save_weights(saved_path)
            self.events.put(('done', (completed, saved_path)))
        except Exception as error:
            self.events.put(('error', str(error)))

    def cancel_training(self):
        self.network.cancel_training = True
        self.train_button.configure(text='Cancelling...', state='disabled')

    def poll_events(self):
        while True:
            try:
                event, payload = self.events.get_nowait()
            except queue.Empty:
                break

            if event == 'progress':
                progress, epoch, total, eta, loss = payload
                self.training_progress.set(progress)
                self.training_info.configure(text=f'{progress:.1%}  |  ETA: {eta:.0f}s')
                self.training_status.configure(text=f'Epoch {epoch}/{total}  |  Loss: {loss:.4f}')
            elif event == 'done':
                completed, path = payload
                self.set_training_state(False)
                self.refresh_files()
                if completed:
                    self.training_status.configure(text='Training completed' if path is None else f'Saved: {path.name}')
                else:
                    self.training_status.configure(text='Training cancelled. No model saved.')
            elif event == 'error':
                self.set_training_state(False)
                self.training_status.configure(text='Training failed')
                if not self.closing:
                    messagebox.showerror('Training failed', payload, parent=self)

        if self.closing and (self.worker is None or not self.worker.is_alive()):
            self.destroy()
            return
        self.poll_id = self.after(50, self.poll_events)

    def test_network(self):
        if self.training:
            return
        try:
            filename = self.test_file_menu.get()
            if filename == self.NO_FILES:
                raise ValueError('No testing dataset available.')
            model = self.network
            selected_model = self.model_menu.get()
            if selected_model != self.CURRENT_MODEL:
                model = NeuralNetwork(self.network.architecture)
                model.load_weights(self.weights_dir / selected_model)

            samples, _, _ = model.load_training_data(self.testing_dir / filename)
            index = random.randrange(len(samples)) if self.random_check.get() else int(self.index_entry.get())
            if not 0 <= index < len(samples):
                raise ValueError(f'Index must be between 0 and {len(samples) - 1}.')

            sample, expected = samples[index]
            output = model.compute_output(sample)
            predicted_digit = int(np.argmax(output))
            expected_digit = int(np.argmax(expected))
            self.draw_digit(sample)
            self.predicted_value.configure(
                text=str(predicted_digit), text_color='#56b86b' if predicted_digit == expected_digit else '#e06666'
            )
            self.expected_value.configure(text=str(expected_digit))
            self.index_label.configure(text=f'Index: {index}')
            for probability, (bar, label) in zip(output, self.probability_rows):
                bar.set(float(probability))
                label.configure(text=f'{probability:.2%}')
        except (OSError, ValueError, TypeError) as error:
            messagebox.showerror('Testing failed', str(error), parent=self)

    def draw_digit(self, sample):
        self.sample = np.asarray(sample)
        canvas = self.digit_canvas
        canvas.delete('all')
        width, height = canvas.winfo_width(), canvas.winfo_height()
        size = min(width, height)
        cell_size = size / 8
        offset_x, offset_y = (width - size) / 2, (height - size) / 2
        for row in range(8):
            for column in range(8):
                intensity = int(29 + 192 * np.clip(self.sample[row * 8 + column], 0, 1))
                color = f'#{intensity:02x}{intensity:02x}{intensity:02x}'
                x = offset_x + column * cell_size
                y = offset_y + row * cell_size
                canvas.create_rectangle(x, y, x + cell_size, y + cell_size, fill=color, outline='#444444')

    def close(self):
        if self.worker is not None and self.worker.is_alive():
            self.closing = True
            self.cancel_training()
            self.training_status.configure(text='Stopping training before closing...')
            return
        if self.poll_id is not None:
            self.after_cancel(self.poll_id)
        self.destroy()
