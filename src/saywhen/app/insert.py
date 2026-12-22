"""Type text into the focused text box as it arrives."""

from pynput.keyboard import Controller


class Typist:
    """Needs the Accessibility permission for the app that runs this process."""

    def __init__(self):
        self.keyboard = Controller()
        self.started = False

    def type(self, piece: str) -> None:
        if not self.started:
            piece = piece.lstrip()  # the first word arrives with a leading space
        if piece:
            self.keyboard.type(piece)
            self.started = True
