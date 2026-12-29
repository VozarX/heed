# The page of the HEED app

Source of `smartarm/app/web` (React, Radix, Tailwind; design D of Dec 29). To run HEED you do not need this folder. To change the page:

    npm install
    npm run build        # writes smartarm/app/web

`src/state.ts` turns the events of smartarm/app/runtime.py into what the page shows; every view reads only from there.
