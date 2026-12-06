# Observed anomalies (phase 2 input of the GPU -> GPU coherence audit)

Sealed input: the auditor reads this file only after the phase-1 report is committed.
Observations only (what was seen, where, how often); no cause is stated here.

| Anomaly | Seen in | Frequency | What is seen |
|---|---|---|---|
| Headless characters | Victory nat286, nat308; XUMA vk191 (arrest scene, ~50 s of play) | intermittent (same scene whole in nat305-307 and vk192) | eyes, teeth, eyebrows and hair cards drawn where the head is; the head's skin (deformed mesh) not drawn or drawn black |
| Indoor shadow flicker | XUMA vk192 (hardware RT, slot store P1-10), lead watching live | seen in that run; vk193 (same, slot store reverted) pending | shadows indoors flicker heavily |
| RT / indirect light flicker (history) | Victory, 2026-11-27 | was frequent; went away when title memory was committed whole | indirect lighting drops to near black every 2-6 frames, then climbs back through the temporal filter; direct sunlight steady |
| Water absent | XUMA vk15x-vk164 | intermittent (present in vk156, vk163, vk170, absent in vk161, vk164) | the sea is drawn as sand or missing in the boat scene |
| Late LODs, low-poly meshes | XUMA vk187, vk190 (lead) | frequent at camera cuts | low-poly meshes (a dog in a car, characters) for a while after a cut; a bridge missing in a jump scene |
| Black flash | XUMA vk187 (police car, coffee shop scenes) | once or twice per run | every texture black for a fraction of a second |
| Porcelain skin (history) | Victory 2026-11-27 | intermittent | skin loses its detail (beard, pores) partway through a scene |
