# Vision MCP Development Notes

- Use the official Python MCP SDK v2 and `MCPServer`.
- Keep dependencies in the repository-local `.venv` managed by `uv`.
- Test tools through the in-memory MCP client as well as direct unit tests.
- Keep the server image-only and task-agnostic.
- The agent interprets images; tools provide precise computation, measurements, and inspectable artifacts.

SDK references:

- https://py.sdk.modelcontextprotocol.io/get-started/
- https://py.sdk.modelcontextprotocol.io/whats-new/