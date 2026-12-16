"""Isolated scope checks using generated identifiers, bytes and isolated registry dependencies."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
from pathlib import Path
import sys
from contextlib import contextmanager, nullcontext
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hypnotrust.studio import datasets


class ScopeTests(unittest.TestCase):
    def test_valid_identifier(self):
        self.assertEqual(datasets.check_identifier(" sample_12 "), "SAMPLE_12")
        datasets.check_upload("synthetic.edf", "synthetic", "SAMPLE_12")

    def test_reserved_identifier_forms(self):
        for label in ("subject", "participant", "sub"):
            for separator in ("", "-", "_", " "):
                with self.subTest(label=label, separator=separator):
                    with self.assertRaisesRegex(ValueError, "protected_recording"):
                        datasets.check_scope(label + separator + "009")

    def test_verified_development_import(self):
        data = b"synthetic PSG"
        annotation = b"synthetic hypnogram"
        def fixture(name, contents):
            return SimpleNamespace(name=name, digest=sha256(contents).hexdigest())

        night = SimpleNamespace(key="synthetic-source", participant="DEMO", night=1,
                                psg=fixture("SC4001X-PSG.edf", data),
                                hypnogram=fixture("SC4001X-Hypnogram.edf", annotation))
        catalog = ModuleType("hypnotrust.studio.sleep_edf")
        catalog.COHORT = "synthetic"
        catalog.NIGHTS_BY_KEY = {night.key: night}
        catalog.Night = SimpleNamespace
        io = ModuleType("hypnotrust.studio.signal_io")
        io.inspect_edf = Mock(return_value=(30., []))
        io.companion_epochs = Mock(return_value=[])
        spec = spec_from_file_location("hypnotrust.studio._synthetic_registry",
                                       Path(datasets.__file__).with_name("registry.py"))
        module = module_from_spec(spec)
        with patch.dict(sys.modules, {catalog.__name__: catalog, io.__name__: io}):
            spec.loader.exec_module(module)
        # Only exercise import validation up to its handoff to the parser.
        class ParserReached(Exception):
            pass

        @contextmanager
        def staged(stream, limit):
            yield Path("synthetic-placeholder"), sha256(stream.read()).hexdigest()

        registry = Mock()
        registry._staged_edf = staged
        db = Mock()
        db.execute.return_value.fetchone.return_value = {
            "dataset": "sleep_edf", "participant": night.participant, "source_key": night.key}
        registry.connect.return_value = nullcontext(db)
        io.inspect_edf.side_effect = ParserReached
        io.companion_epochs.side_effect = ParserReached
        with self.assertRaisesRegex(ValueError, "checksum_mismatch"):
            module.Registry.import_recording(registry, "DEMO", night.psg.name, BytesIO(b"different"), "sleep_edf")
        io.inspect_edf.assert_not_called()
        with self.assertRaises(ParserReached):
            module.Registry.import_recording(registry, "DEMO", night.psg.name, BytesIO(data), "sleep_edf")
        with self.assertRaisesRegex(ValueError, "checksum_mismatch"):
            module.Registry.attach_annotations(registry, "synthetic", night.hypnogram.name,
                                               BytesIO(b"different"), confirmed=True)
        io.companion_epochs.assert_not_called()
        with self.assertRaises(ParserReached):
            module.Registry.attach_annotations(registry, "synthetic", night.hypnogram.name,
                                               BytesIO(annotation), confirmed=True)


if __name__ == "__main__":
    unittest.main()
