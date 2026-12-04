import asyncio
import tempfile
import unittest

from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from dataset import DigitsDataset
from network import NeuralNetwork
from tui import DianeTUI


class TUITests(unittest.IsolatedAsyncioTestCase):
    async def test_keyboard_mouse_training_and_models(self):
        with create_pipe_input() as terminal_input, tempfile.TemporaryDirectory() as root:
            ui = DianeTUI(NeuralNetwork([64, 16, 10], 0.5, 42), DigitsDataset(), root, input=terminal_input, output=DummyOutput())
            task = asyncio.create_task(ui.app.run_async())
            try:
                await asyncio.sleep(0.15)
                terminal_input.send_text('\x1b[B\r')
                await asyncio.sleep(0.15)
                self.assertEqual(ui.page, 'Training')
                self.assertEqual(ui.zone, 'main')
                terminal_input.send_text('\r\x7f\x7f\x7f10\r')
                await asyncio.sleep(0.15)
                self.assertEqual(ui.settings['epochs'], 10)
                ui.settings['autosave'] = False
                ui.start_training()
                for _ in range(100):
                    if not ui.training:
                        break
                    await asyncio.sleep(0.05)
                self.assertFalse(ui.training)
                self.assertEqual(len(ui.history), 10)
                self.assertEqual(len(ui.sample['contributions']), 5)
                ui.evaluate('test')
                self.assertEqual(ui.evaluation['confusion_matrix'].sum(), 360)
                ui.save_model()
                self.assertEqual(len(ui.model_files()), 1)
                ui.load_model(ui.model_files()[0])
                self.assertEqual(ui.history, [])
                terminal_input.send_text('\x1b[<0;5;8M\x1b[<0;5;8m')
                await asyncio.sleep(0.15)
                self.assertEqual(ui.page, 'Inference')
                terminal_input.send_text('\x1b[<0;25;6M\x1b[<0;25;6m')
                await asyncio.sleep(0.15)
                self.assertEqual(ui.editing, 'index')
                terminal_input.send_text('\x1b')
                await asyncio.sleep(0.65)
                terminal_input.send_text('\x1b[<0;55;16M\x1b[<0;55;16m')
                await asyncio.sleep(0.15)
                self.assertEqual(ui.page, 'Network')
            finally:
                ui.app.exit()
                await task


    async def test_network_schema_render(self):
        from prompt_toolkit.output import DummyOutput

        with create_pipe_input() as terminal_input, tempfile.TemporaryDirectory() as root:
            ui = DianeTUI(NeuralNetwork([64, 16, 10], 0.5, 42), DigitsDataset(), root, input=terminal_input, output=DummyOutput())
            ui.page = 'Network'
            ui.build_page()
            flat = ''.join(fragment[1] for row in ui.main_rows for fragment in row)
            self.assertIn('INPUT', flat)
            self.assertIn('HIDDEN', flat)
            self.assertIn('OUTPUT', flat)
            self.assertIn('Dominant routes', flat)

    async def test_cancel_training(self):
        with create_pipe_input() as terminal_input, tempfile.TemporaryDirectory() as root:
            ui = DianeTUI(NeuralNetwork([64, 16, 10], 0.5, 42), DigitsDataset(), root, input=terminal_input, output=DummyOutput())
            ui.settings.update(epochs=100000, patience=0, autosave=True)
            ui.start_training()
            ui.cancel_training()
            await asyncio.to_thread(ui.worker.join, 5)
            self.assertFalse(ui.training)
            self.assertFalse(ui.model_files())
            self.assertIn('cancelled', ui.status)

    async def test_responsive_pages_and_model_pagination(self):
        from prompt_toolkit.data_structures import Size
        from prompt_toolkit.utils import get_cwidth

        class SizedOutput(DummyOutput):
            width = 80
            height = 24

            def get_size(self):
                return Size(rows=self.height, columns=self.width)

        with create_pipe_input() as terminal_input, tempfile.TemporaryDirectory() as root:
            output = SizedOutput()
            ui = DianeTUI(NeuralNetwork([64, 16, 10], 0.5, 42), DigitsDataset(), root, input=terminal_input, output=output)
            ui.settings.update(epochs=3, autosave=False)
            ui.start_training()
            await asyncio.to_thread(ui.worker.join, 5)
            self.assertFalse(ui.training)
            ui.evaluate('test')
            for _ in range(50):
                ui.write_model()
            original = ui.fit_row

            def checked_row(fragments, width):
                self.assertLessEqual(sum(get_cwidth(fragment[1].rstrip('\n')) for fragment in fragments), width)
                return original(fragments, width)

            ui.fit_row = checked_row
            for width, height in [(80, 24), (100, 28), (120, 30), (160, 40)]:
                output.width, output.height = width, height
                for page in ui.PAGES[:-1]:
                    ui.page = page
                    ui.build_page()
                    self.assertLessEqual(len(ui.main_rows), height - 6, (page, width, height))
                    self.assertTrue(all(row < height - 6 for row in ui.action_rows))
                    self.assertTrue(all(sum(get_cwidth(fragment[1].rstrip('\n')) for fragment in row) <= width - 20 for row in ui.main_rows))
            ui.page = 'Models'
            ui.build_page()
            ui.activate(2)
            self.assertEqual(ui.model_page, 1)
