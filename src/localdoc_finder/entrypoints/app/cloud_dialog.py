"""The "what will be sent" dialog shown before a cloud request."""

from dataclasses import dataclass

from PySide6.QtWidgets import QApplication, QCheckBox, QMessageBox

from localdoc_finder.entrypoints.app.assistant import CloudPreview

REMEMBER_TEXT = "Don't ask again (undo in Settings → Cloud & Privacy)"


@dataclass(frozen=True)
class CloudAnswer:
    """What the user decided: ``send`` this request, and ``remember`` that for the session."""

    send: bool
    remember: bool = False


def confirm_cloud_dialog(preview: CloudPreview) -> CloudAnswer:
    """Show the privacy badge and let the user inspect the exact text before anything is sent."""
    box = QMessageBox(QApplication.activeWindow())  # owned by the popup, so it stays on top of it
    box.setWindowTitle("Answer better with the cloud?")
    ranking = f"\n{preview.ranking}" if preview.ranking else ""
    note = f"\n{preview.shield}" if preview.shield else ""
    box.setText(preview.badge + ranking + note)
    provider = preview.destination.split(" / ", 1)[0]
    box.setInformativeText(f"Nothing is sent until you choose Send to {provider}.")
    box.setDetailedText(preview.text)  # the "View what will be sent" panel
    remember = QCheckBox(REMEMBER_TEXT)
    remember.setChecked(True)  # asked once, then never again, unless the user unticks it
    box.setCheckBox(remember)
    send = box.addButton(f"Send to {provider}", QMessageBox.ButtonRole.AcceptRole)
    keep = box.addButton("Keep on this PC", QMessageBox.ButtonRole.RejectRole)
    box.setEscapeButton(keep)
    box.exec()
    sent = box.clickedButton() is send
    return CloudAnswer(sent, remember=sent and remember.isChecked())  # cancelling remembers nothing
