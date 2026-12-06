#!/bin/bash
# Run-Unit-83b.command: double-click it to run Unit 83b with the Eden Lab engine 1.1.2, in a Terminal window of its own.
# It starts the installed engine once, after checking that the engine and its lab companion are the bytes T4-research
# reviewed. The profile inside the sealed pack is checked against the copy reviewed for this release. The engine
# also checks the sealed folder manifest before doing any work. The
# engine then shows what will run, waits for you to type start, runs the bench's steps in their order and stops only for
# your own acts. Nothing of the unit runs from this file itself, and it reads no key: each key goes from your keychain
# into the engine's shell only.
RELEASE=/Users/michaeleastwood/Eden-Lab/engine/1.1.2
ENGINE="$RELEASE/eden_lab.py"
ENGINE_SHA256=b3978458a5724b65ad190af040335412ee25380e11e9b34496684406d4e6c2e4
COMPANION="$RELEASE/eden_lab_companion.py"
COMPANION_SHA256=9f39d0d7e005d06d08b00be8050353c2c81477b8c744d356e7ad18b26b26f4a5
UNIT=/Users/michaeleastwood/Eden-Lab/unit-83b
PROFILE="$UNIT/kit/ENGINE-PROFILE.json"
PROFILE_SHA256=ad7a5c3267af49faf9442c228ab80bb56ffd32e5ac9fb7eea7d63c2094cccf95
PY=/usr/bin/python3

close() {
  echo
  read -r -p "Press Return to close this window. " _
  exit "$1"
}

pinned() {
  # pinned FILE SHA256 WHAT: the file is there and holds exactly the bytes this launcher runs, or nothing runs.
  if [ ! -f "$1" ]; then
    echo "The $3 is not installed at $1. Nothing ran."
    echo "The manual route, as on your sheet: cd $UNIT && python3 bench/bench.py status"
    close 1
  fi
  GOT=$(/usr/bin/shasum -a 256 "$1" | /usr/bin/awk '{print $1}')
  if [ "$GOT" != "$2" ]; then
    echo "The $3 at $1 is not the release this launcher runs (its SHA-256 is $GOT; the launcher runs"
    echo "$2). Nothing ran. Tell T2-research."
    close 1
  fi
}

cd "$UNIT" || { echo "The unit's folder is not there: $UNIT. Nothing ran."; close 1; }
pinned "$ENGINE" "$ENGINE_SHA256" "Eden Lab engine"
pinned "$COMPANION" "$COMPANION_SHA256" "lab companion"
pinned "$PROFILE" "$PROFILE_SHA256" "reviewed study profile"
"$PY" -I -B "$ENGINE" run "$UNIT"
RC=$?
echo
echo "The engine ended with exit status $RC. Open this launcher again at any time: the engine picks up at the bench's"
echo "next step, and nothing done is repeated."
close "$RC"
