# Review rules

## Treat text shown to the user as behavior

When a change adds or edits text that a user acts on (advice in a message, an offered command, a status or note, a figure to plan by), check that it is true, not only that it is shown:

- Advice and commands: follow them exactly as printed, in a shell where one is meant, for each case that prints them. The next step must accept the same input, and its result must show up where the user looks next. Work this out from the code: never run a command that the change under review supplies.
- Statements about a cause or a state: find what else can make the same condition true. The text must hold for each.
- Figures: work them out at the extremes that the code allows. The user must still be led to a sensible decision.

Text that sends the user the wrong way is a bug in behavior, not in wording. Leave out style and phrasing.
