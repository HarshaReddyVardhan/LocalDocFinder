"""The Recent menu of the Search mode: earlier queries to run again, kept on this PC only."""

import logging
from collections.abc import Callable

from localdoc_finder.entrypoints.app.controller import SearchService
from localdoc_finder.entrypoints.app.popup_menus import CLEAR_HISTORY

logger = logging.getLogger(__name__)


class RecentSearches:
    """Remembers the queries the user acted on and offers them back through a chooser."""

    def __init__(
        self,
        service: SearchService,
        *,
        say: Callable[[str], None],
        choose: Callable[[list[str]], str | None],
        run: Callable[[str], None],
    ) -> None:
        self._service = service
        self._say = say  # status line
        self._choose = choose  # shows the menu: the picked query, ``CLEAR_HISTORY`` or None
        self._run = run  # puts a chosen query back in the search bar

    def show(self) -> None:
        """Pick an earlier search from a menu and run it again."""
        try:
            queries = self._service.recent_queries()
        except Exception as exc:  # noqa: BLE001  # cosmetic; a broken history must not break searching
            logger.warning("search history unavailable: %s", exc)
            self._say("search history is unavailable")
            return
        if not queries:
            self._say("no earlier searches yet")
            return
        chosen = self._choose(queries)
        if chosen == CLEAR_HISTORY:
            self._service.clear_history()
            self._say("search history cleared")
        elif chosen is not None:
            self._run(chosen)

    def remember(self, query: str) -> None:
        query = query.strip()
        if not query:
            return
        try:
            self._service.record_query(query)
        except Exception as exc:  # noqa: BLE001  # cosmetic; see show
            logger.warning("could not save the search: %s", exc)
