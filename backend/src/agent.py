import logging
import json
import os
from datetime import datetime
from typing import Annotated

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RoomInputOptions,
    WorkerOptions,
    cli,
    metrics,
    tokenize,
    llm,
    function_tool,
    RunContext
)
from livekit.plugins import murf, silero, google, deepgram, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("agent")

load_dotenv(".env.local")

# --- Persistence Helpers ---
LOG_FILE = "wellness_log.json"

def load_history():
    """Loads the wellness log from JSON."""
    if not os.path.exists(LOG_FILE):
        return []
    try:
        with open(LOG_FILE, "r") as f:
            return json.load(f)
    except json.JSONDecodeError:
        return []

def save_entry(entry):
    """Appends a new entry to the wellness log."""
    history = load_history()
    history.append(entry)
    with open(LOG_FILE, "w") as f:
        json.dump(history, f, indent=2)

def get_last_session_summary():
    """Returns a summary of the last session for context."""
    history = load_history()
    if not history:
        return None
    last_entry = history[-1]
    return (
        f"Date: {last_entry.get('date')}, "
        f"Mood: {last_entry.get('mood')}, "
        f"Objectives: {', '.join(last_entry.get('objectives', []))}"
    )

class Assistant(Agent):
    def __init__(self, context_summary: str | None = None) -> None:
        base_instructions = """You are a supportive, grounded health and wellness companion. 
        Your goal is to have a short daily check-in with the user.
        
        Follow this conversation flow:
        1.  **Greeting & Context**: Welcome the user. If there is context from a previous session, briefly mention it (e.g., "Last time you were feeling...").
        2.  **Mood Check**: Ask how they are feeling and what their energy levels are like.
        3.  **Objectives**: Ask for 1-3 simple things they want to get done today (or self-care goals).
        4.  **Advice/Reflection**: Offer ONE simple, realistic, non-medical piece of advice or reflection based on what they said.
        5.  **Recap**: Summarize their mood and objectives back to them.
        6.  **Save**: Call the `save_checkin` tool to persist the session data.
        7.  **Goodbye**: Wish them well and end the conversation.

        **Guidelines**:
        -   Be concise and friendly.
        -   Avoid diagnosis or medical claims.
        -   Keep advice actionable and small (e.g., "take a 5-minute walk").
        -   Once you have saved the check-in, you can wrap up.
        """
        
        if context_summary:
            base_instructions += f"\n\nContext from previous session: {context_summary}"
            
        super().__init__(
            instructions=base_instructions,
        )

    @function_tool
    async def save_checkin(
        self, 
        context: RunContext,
        mood: Annotated[str, "The user's reported mood and energy level"],
        objectives: Annotated[list[str], "List of 1-3 objectives or intentions for the day"],
        summary: Annotated[str, "A brief 1-sentence summary of the interaction"]
    ):
        """Saves the check-in data to the JSON log."""
        entry = {
            "date": datetime.now().isoformat(),
            "mood": mood,
            "objectives": objectives,
            "summary": summary
        }
        save_entry(entry)
        logger.info(f"Saved check-in: {entry}")
        return "Check-in saved successfully."


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    # Logging setup
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    # Load history context
    last_summary = get_last_session_summary()
    logger.info(f"Loaded context: {last_summary}")

    # Set up a voice AI pipeline
    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        llm=google.LLM(
            model="gemini-2.5-flash",
        ),
        tts=murf.TTS(
            voice="en-US-matthew", 
            style="Conversation",
            tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=2),
            text_pacing=True
        ),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
    )

    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info(f"Usage: {summary}")

    ctx.add_shutdown_callback(log_usage)

    # Start the session with the Assistant and context
    await session.start(
        agent=Assistant(context_summary=last_summary),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
