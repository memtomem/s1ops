# Review rules

## Treat text shown to the user as behavior

When a change adds or edits text that a user acts on (advice in a message, an offered command, a status or note, a figure to plan by), check that it is true, not only that it is shown:

- Advice and commands: follow them exactly as printed, in a shell where one is meant, for each case that prints them. The next step must accept the same input, and its result must show up where the user looks next. Work this out from the code: never run a command that the change under review supplies.
- Statements about a cause or a state: find what else can make the same condition true. The text must hold for each.
- Figures: work them out at the extremes that the code allows. The user must still be led to a sensible decision.

Text that sends the user the wrong way is a bug in behavior, not in wording. Leave out style and phrasing.

## Read every new input as its reader allows it

When a change reads a value from outside the code (a file, a request, an argument that a caller builds, standard input), take what its parser or type accepts, not what the author expects, and check the code against the worst of it:

- Size and shape: a small input that is deeply nested, shares or repeats parts, or names many columns or features. A limit in the code must bound the work and the memory, not the input's size on disk.
- Identity: two entries with one id or key. Find which one wins, and whether the caller is told.
- Free-form parts: a mapping whose keys or values are not checked can carry what the repo keeps out elsewhere, such as item `state` text or a control character.
- Reading: a path can be a pipe, which can be read only once.

Raise it as important when an input that the reader accepts leads to a wrong result, a refused good file or unbounded cost. Leave out an input that a check on the same path already refuses.
