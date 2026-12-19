#!/bin/sh
# Skaera controls own input, fills, shadows and motion in the Linux launcher.
# Only the artwork and save preview are app content. Neither needs a custom
# fill or painter. The non-Skaera frontend for other platforms is separate.
# Adapted from Skiff's scripts/check-nothing-custom.sh.
# MIT License
#
# Copyright (c) 2026 Mars7x
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
set -eu
cd "$(dirname "$0")/.."

ALLOWED=""

find crates/echora-launcher/src/desktop -name '*.rs' \
    ! -path '*/ui_tests.rs' ! -path '*/ui_tests/*' | sort |
    xargs awk -v allowed="$ALLOWED" '
function marked(file, at,    i, kind, rest) {
    # A marker in the lines above `at` (or on it) allows it, if its kind is
    # one of the allowed.
    for (i = at; i >= at - 12 && i >= 1; i--) {
        if (index(lines[i], "nothing-custom:") == 0) continue
        rest = lines[i]
        sub(/.*nothing-custom:[ \t]*/, "", rest)
        kind = rest
        sub(/[ ,].*/, "", kind)
        if ((" " allowed " ") ~ (" " kind " ")) return 1
        printf "%s:%d: unknown nothing-custom kind \"%s\"\n", file, i, kind
        bad = 1
        return 1
    }
    return 0
}
function check(file,    i, j, from, to, found, line) {
    for (i = 1; i <= n; i++) {
        line = lines[i]
        # Comments say what code does; only code is checked.
        if (line ~ /^[ \t]*\/\//) continue
        why = ""
        if (line ~ /(press_fill|hover_fill|rimmed_[a-z_]*)[ \t]*\(/) {
            why = "a raw hover or press fill: use a widget (Button, a row, ListView)"
        } else if (line ~ /canvas[ \t]*\(/) {
            why = "painting on a canvas: use a widget"
        } else if (line ~ /(header_shadow|footer_shadow|scroll_shadow|linear_gradient)[ \t]*\(/) {
            why = "a shadow placed by hand: cast it from Skaera ToolbarView (top_bar, bottom_bar, scroll)"
        } else if (line ~ /\.rounded(_[a-z0-9]+)?\(/) {
            # The element this is part of: back to where it starts, on to
            # where its children (or the next element) start.
            from = i
            for (j = i - 1; j >= 1 && j >= i - 12; j--) {
                if (lines[j] ~ /div\(\)|img\(|\.child\(|\.children\(|;[ \t]*$/) break
                from = j
            }
            # The last line of a statement (`.bg(..);`) is still part of the element.
            to = i
            for (j = i + 1; j <= n && j <= i + 12 && line !~ /;[ \t]*$/; j++) {
                if (lines[j] ~ /div\(\)|\.child\(|\.children\(|^[ \t]*\}/) break
                to = j
                if (lines[j] ~ /;[ \t]*$/) break
            }
            found = 0
            for (j = from - 1; j <= to; j++) {
                if (j >= 1 && lines[j] ~ /\.bg\(|\.backdrop_blur\(/) found = 1
            }
            # An element kept in a `let` and filled after: `bubble.bg(..)`.
            held = ""
            for (j = i; j >= 1 && j >= i - 12; j--) {
                if (lines[j] ~ /let [a-z_]+ = /) {
                    held = lines[j]
                    sub(/.*let /, "", held)
                    sub(/ = .*/, "", held)
                    break
                }
                if (lines[j] ~ /;[ \t]*$/ && j < i) break
            }
            if (held != "") {
                for (j = to + 1; j <= n && j <= to + 15; j++) {
                    if (lines[j] ~ ("(^|[^a-z_])" held "[ \t]*$") && lines[j + 1] ~ /^[ \t]*\.bg\(/) found = 1
                    if (index(lines[j], held ".bg(") > 0) found = 1
                }
            }
            if (found) why = "a rounded box with a fill of its own: use a widget (Button, Tag, Badge, Avatar, a row)"
        }
        if (why != "" && !marked(file, i)) {
            printf "%s:%d: %s\n    %s\n", file, i, why, line
            bad = 1
        }
    }
}
FNR == 1 && NR != 1 { check(name); n = 0 }
{ name = FILENAME; lines[++n] = $0 }
END {
    if (n > 0) check(name)
    if (bad) {
        print ""
        print "Hand-built controls in app code (scripts/check-nothing-custom.sh says what is allowed)."
        exit 1
    }
}
'
