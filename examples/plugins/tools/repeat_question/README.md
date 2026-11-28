# Repeat question

A minimal tool with no resources, optional services or model calls. It returns
the original question repeated with newline separators, plus a JSON summary
containing the repetition count. There is no source-evidence claim.

`count` is an integer from 1 to 10, default 1. The accompanying
`repetition.json` selects 2; a workspace tool override can change it.
The parser rejects unknown fields, booleans and out-of-range values.

Create a Repetition project and ask `hello`; the expected answer contains two
copies of that question. This is a contract example, not a useful research
analysis.
