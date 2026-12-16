"""Ensure the checked-in comparison is generated from the same records."""
import unittest
from xml.etree import ElementTree

from tools import figure


class FigureTests(unittest.TestCase):
    def test_render_matches_repository(self):
        svg = figure.render()
        ElementTree.fromstring(svg)
        self.assertEqual(svg, figure.TARGET.read_text(encoding="utf-8"))
