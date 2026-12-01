import React, { useEffect, useState } from "react";
import { Player } from "@/game/engine";
import classNames from "classnames";
import { GameClient } from "@/game/engine-v2";

const CountdownTimer = ({
  active,
  player,
  game,
}: {
  active: boolean;
  player: Player;
  game: GameClient;
}) => {
  const { timeControl } = game;
  const ticking = active && !game.isReplayMode;
  const [remainingTime, setRemainingTime] = useState<number | null>(null);

  useEffect(() => {
    const timeLeft = game.getPlayerTimeLeftMs(player);
    setRemainingTime(timeLeft);
  }, []);

  useEffect(() => {
    const timeLeft = game.getPlayerTimeLeftMs(player, ticking);
    if (timeLeft === null) return;

    // Update the remaining time when elapsed changes, even if it's not our turn.
    setRemainingTime(timeLeft);

    // Replay clocks show the active turn without advancing time.
    if (!ticking) return;

    // Set up the countdown interval only for a live, active turn.
    const intervalId = setInterval(() => {
      const timeLeft = game.getPlayerTimeLeftMs(player, true);
      if (timeLeft === null) return;
      setRemainingTime(timeLeft);

      if (timeLeft <= 0) {
        clearInterval(intervalId);
      }
    }, 100);

    // Clean up when ticking stops or when the component unmounts.
    return () => clearInterval(intervalId);
  }, [timeControl, ticking, game.turn]);

  const formatTime = (timeInMs: number | null) => {
    if (!timeControl || timeControl.time === 0) return "-";
    if (timeInMs === null) return "";
    if (timeInMs < 10000) {
      const tenths = Math.floor(Math.max(0, timeInMs) / 100);
      return `0:0${Math.floor(tenths / 10)}.${tenths % 10}`;
    }

    const totalSeconds = Math.floor(timeInMs / 1000);
    const minutes = Math.floor(totalSeconds / 60);
    const seconds = totalSeconds % 60;
    return `${String(minutes).padStart(1, "0")}:${String(seconds).padStart(
      2,
      "0"
    )}`;
  };

  return (
    <div className="text-center flex justify-center items-center">
      <div
        className={classNames(
          active ? "bg-gray-900" : "bg-gray-500",
          "w-36 shrink-0 rounded-xl px-4 text-right text-2xl tabular-nums",
          player === "BLUE" ? "text-blue-300" : "text-red-300"
        )}
      >
        <p className={!timeControl || timeControl.time === 0 ? "text-center" : undefined}>
          {formatTime(remainingTime)}
        </p>
      </div>
    </div>
  );
};

export default CountdownTimer;
