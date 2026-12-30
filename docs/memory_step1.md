# Memory, step 1 (Dec 30)

Rule: remember what the camera cannot show; where the camera and the memory disagree, the camera wins.

**Now.** For each thing in a container: the spot it was put (or last seen), and its shape from when it stood on the table. Picking such a thing looks for it
there (`WorldModel.find_in`), grips it with the depth grasp finder, and lifts off what is in the way; what was lifted goes back afterwards.

**Diary** (`perception/memory.py`). The table is compared before and after every command, so the person's own moves are noted too. The planner gets the last ten
moves, and for each thing HEED took from the table a region `where_<name>_was` ("put it back").

**Also.** A personal thing is left out with the reason; the rest of the command still runs.

**Checked** in the simulator with the stand-in vision, on one table (`unseen:6`, seed 3): box out of the bin and both things back where they were; box under
another thing in the bin; a thing moved by hand between commands. Tidying six other tables (seeds 20-25) gave the same results as before.

**Weak points seen.**
- In a crowded bin a grip can fail three times, and the thing in the way may be lifted under the wrong name before the right one comes out.
- Names inside a container are less reliable than on the table.
- The diary can read a tall thing leaning out of the bowl as moved by hand.
- A covering thing nobody can name is set down beside the container and reported.

**Not done:** moving to the next object while the models are still looking at the last photo.
