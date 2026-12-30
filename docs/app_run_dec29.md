# First real run in the new app (Dec 29, unseen:6, seed 3, DeepSeek + SAM 2) and what it changed

| What happened | Why | Now |
|---|---|---|
| The brown object toppled, became "wooden spoon"; HEED searched three times for the old name | a fallen thing looks different, and every look could invent new things | during a command nothing new can come to the table: what looks new is matched to what is missing (`Sight._who_else`) |
| "White cup is in the bowl" while it lay beside it as "white and green bottle" | the old name was not on the table any more, so it counted as inside | same fix |
| "Small dark object landed outside the bin", but it was inside | nobody could name a dark thing in the dark bin | the bin's contents rose by 8 mm where it went in: that counts (`WorldModel._note_rise`) |
| The ball under the bottle was searched for three times | it could not be seen any more | it was seen to go in and the bowl is no emptier: still inside (`_still_filled`) |
| The bottle fell out of the bowl | two balls already filled it | HEED aims at the emptiest spot, and refuses when even that is 10 mm above the rim (CONTAINER_FULL) |
| "It looks personal, please name it", one sentence after it was named | the rule read the last sentence only | a sentence that points back ("it", "again") keeps the name; "yes" counts; so does the only thing on the table |
| "aren't fruit or blocks, so there's nothing to tidy" | the planner's tidy rule was written for the first six toys | it names what it leaves out and asks where it goes |

## When is a container full?

Physics only: practice objects let go over the container one after the other, as `place` does (three into the bowl, four into the bin). "Above the rim" is the height of what
already lies under the thing at the spot where it is let go.

| | centre (203 drops) | emptiest spot (322 drops) |
|---|---|---|
| bowl, 2nd / 3rd thing stays in | 62% / 52% | 63% / 57% |
| bin, 2nd / 3rd / 4th | 62% / 55% / 38% | 61% / 67% / 50% |
| more than 5 mm above the rim | 31% of 89 | 7% of 82 |
| below the rim | 92% of 111 | 92% of 237 |

The two columns are not the same tables throughout (29 and 46 finished), and "stays in" is the simulator's strict rule (centre below the rim + 3 cm).

## Check on other tables (practice objects, camera only, stand-in vision)

Seven tables, 36 releases: 34 verdicts agree with the simulator. One "yes" was a tall box that stands in the bin and sticks out; one "no" was wrong and was tried again.
No thing got a second name. The real DeepSeek has not run with these changes yet.
