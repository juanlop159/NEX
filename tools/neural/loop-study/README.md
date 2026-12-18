# Loop study on Apple M4

[Runbook and caveats](../LOOP.md) · [Token measurements](tokens.jsonl) · [Pixel counts](identity.json)

## Same source face, same seeds

| Base | Original region update | Protected update |
| --- | --- | --- |
| ![initial](portrait-lock-metal/image.png) | ![original](../study/portrait-v2-metal/region-1.png) | ![protected](portrait-lock-metal/region-1.png) |

The first portrait candidate formerly changed 35,819 pixels inside the
chosen rectangles. The protected version changed zero there and 23,003
elsewhere. All six CPU and Metal alternatives preserved every protected
pixel. Locks will also preserve an incorrect pupil or expression. They
do not solve identity transfer across poses.

## Hand selection trials

| First observer | High five | Stop |
| --- | --- | --- |
| ![near-touching fingers](spread/attempt-2/image.png) | ![wrong side](spread3/attempt-1/image.png) | ![surface artifacts](spread4/attempt-1/image.png) |

- [Pilot](spread/search.json) stopped at seed 17 after rejecting two hands
  at seed 211. Two fingers touched despite 21 confident observations.
  The later gap diagnostic flags that case. The pilot receipt predates it.
- [Second batch](spread2/search.json) exhausted four seeds without a match.
- [Third batch](spread3/search.json) passed the geometric checks but
  produced a dorsal view. [Fourth batch](spread4/search.json) got the
  palm direction right but still has exaggerated creases and nearly
  touching fingertips. A review candidate is never automatic acceptance.

The two checks for rendering equivalence produced byte-identical results
using the full and compact requests on the same local build. The checksum
for the retry PNG was 8f0342ddd21deb754b553a864417cc5ab951359845059bc2ee4b47e2319f1e9e.
The STUDIO AVI checksum was eee32eda1b4a2ab0d616e48f4a5a64a8dc9bd81b761e6cfa28c918caa4c2bd4c.
