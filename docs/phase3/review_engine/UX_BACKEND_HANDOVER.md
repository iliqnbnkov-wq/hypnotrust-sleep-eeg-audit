# HT-P3-004R backend handover for HT-P3-006B-R1

The Workstation integration is in `feature/unified-workstation-integration` at `428e424e0c1b19514d4a10cf476d505cf5582960`. See the [integration notes](../unified_workstation/INTEGRATION.md) for the application path and supported review workflow.

The science implementation continues in `feature/clinical-review-engine` from `2e9890a64291dabccedbe56eca49c0b3965743a7`. The separate `ht006b` checkout on `feature/workstation-ux-v2` contained pending changes under `src/hypnotrust/studio/ux` at the initial checkpoint `3885ab884327f001004ebed57111e6b9772e77bc`. The same checkout later showed a clean Workstation branch at `754034de0e0c88c51c4bdba6bb71bbf1f09e6176` with the separate HT-P3-006B-R1 commits. The sibling `HT-P3-006B.bundle` contains the earlier checkpoint. The science branch implements the service available for the Workstation agent to connect.

Use the [integration contract](INTEGRATION_CONTRACT.md) to wire the separate Workstation views. The backend imports no Streamlit widgets and uses the existing local Registry. Test the exchange against [synthetic payloads](synthetic_contract_example.json) or create a synthetic EDF with `synthetic_edf()` and import it into a temporary registry. Existing evidence actions can use the current `ReviewSource` protocol independently, while queued group decisions go through `ReviewBackend.decide()`.

```python
from hypnotrust.studio.review_backend import ReviewBackend
from hypnotrust.studio.review_budget import ReviewBudget

backend = ReviewBackend(registry)
context = backend.context(recording_id)
window = backend.signal({
    "recording": recording_id,
    "recording_sha256": context["recording_sha256"],
    "start": start_s,
    "end": end_s,
    "channel_indices": tuple(selected_channels),
    "sampling": "native",
})
stages = backend.hypnograms(context, start_s, end_s)
queue = backend.queue(context, ReviewBudget("minutes", 5), lane="deviation", limit=25)
selected_report = backend.report(context, "json", "bg", selection=queue["selection"])
```

The selected scope and unique elapsed exposure travel with `queue["selection"]`. A group detail returns full original evidence and its own history. Send the latest decision revision when adding a human decision. On a conflict, refresh the data and present the recorded change. Select native samples to calculate waveform measurements. Stored stage prediction, annotation and spectral roles are explicit. Preserve missing-channel and unverified-alignment states in respiratory views.

The integrated workflow verifies this contract in `tests/studio/ux/test_unified_workstation.py`. Review writes from the Workstation require current evidence revisions and the observed decision revision. The backend also supports clients that intentionally adjudicate a pinned historical group.
