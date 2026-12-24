# Soiling Labelling Rules

These rules are for drawing soiling masks with `tools/label_soiling`, on photos of whole buildings from Hznu
Facade and on close-up drone photos from the BFDD test flight. No published score uses such masks.

Each photo gets one of three values per pixel: **soiled**, **clean** or **unsure**. Anything left unpainted
counts as clean, so look over the whole facade before marking a photo as done.

Only walls, windows and doors count. On photos of whole buildings, sky, ground, trees and cars are dimmed
and are never scored. The drone photos have no part labels, so nothing is dimmed there. Paint dirty-looking
roofs, solar panels and plants as unsure.

## Soiled

Paint a deposit that cleaning could remove:

- dark streaks and run marks below sills, ledges, pipes and air conditioners
- green, black or brown growth such as algae, mould and moss
- rust stains running down from metal
- white or grey mineral marks, bird droppings and splash marks
- grime that visibly darkens part of a surface compared with the same material next to it
- dirt, run marks and dust on glass and frames

## Clean

- shadows, including soft ones under ledges and balconies
- reflections in glass, and curtains or objects behind it
- cracks, peeling paint, missing plaster and repair patches, unless dirt lies on top of them
- the natural pattern or colour change of stone, brick and tiles
- joints, vents, cables, pipes, signs and air conditioners themselves

## Unsure

Use this when you cannot tell after zooming in: a faint tint that could be shade, a wet patch, an area
that is blurred, overexposed or too far away. Unsure pixels are left out of every score. Do not guess.

## Edges

- **Frames and sills** belong to the surface next to them. Dirt on a sill or frame is soiled.
- **Stone bands and cornices** are wall. Dark tops of ledges are usually dirt; an even shadow line is not.
- **Streaks:** follow the visible outer edge. If gaps between streaks are narrower than the streaks,
  paint the group as one area.
- **Fading edges:** stop where you can no longer see a difference from the clean surface at normal zoom.
- Ignore marks smaller than about 10 pixels across.

## Consistency

After the first 20 photos, 5 of them come back without their first mask. The overlap between the two
passes shows how consistent the labels are. A model that reaches it is as good as labelling by hand.
