"""Shared Tk application state for robot-aware workspaces."""

from __future__ import annotations

import tkinter as tk
from typing import Callable, List

from core.robotics import RobotRepository, RobotSpec


RobotListener = Callable[[RobotSpec], None]


class ApplicationState:
    """Global robot context and status variables shared by all GUI modules."""

    def __init__(self, root: tk.Misc, repository: RobotRepository | None = None):
        self.root = root
        self.repository = repository or RobotRepository()
        robot_ids = self.repository.list_robot_ids()
        initial_robot = "PUMA" if "PUMA" in robot_ids else robot_ids[0]

        self.robot_id = tk.StringVar(master=root, value=initial_robot)
        self.dof = tk.StringVar(master=root)
        self.convention = tk.StringVar(master=root, value="POE / Screws espacial")
        self.model_status = tk.StringVar(master=root, value="Modelo listo")
        self.status = tk.StringVar(master=root, value="Listo")
        self.warning = tk.StringVar(master=root, value="")
        self.elapsed = tk.StringVar(master=root, value="")
        self.progress = tk.DoubleVar(master=root, value=0.0)
        self._listeners: List[RobotListener] = []
        self._robot = self.repository.get(initial_robot)
        self.dof.set(str(self._robot.dof))

    @property
    def robot(self) -> RobotSpec:
        return self._robot

    @property
    def available_robots(self) -> List[str]:
        return self.repository.list_robot_ids()

    def subscribe_robot(self, listener: RobotListener, notify: bool = True) -> None:
        self._listeners.append(listener)
        if notify:
            listener(self._robot)

    def set_robot(self, robot_id: str) -> RobotSpec:
        robot = self.repository.get(robot_id)
        self._robot = robot
        self.robot_id.set(robot.id)
        self.dof.set(str(robot.dof))
        self.model_status.set("Modelo listo")
        self.status.set(f"Robot activo: {robot.name}")
        self.warning.set("")
        for listener in list(self._listeners):
            listener(robot)
        return robot

    def set_busy(self, message: str) -> None:
        self.status.set(message)
        self.progress.set(20.0)

    def set_ready(self, message: str = "Listo", elapsed: float | None = None) -> None:
        self.status.set(message)
        self.progress.set(0.0)
        self.elapsed.set("" if elapsed is None else f"{elapsed * 1000:.1f} ms")

    def set_error(self, message: str) -> None:
        self.status.set("Error")
        self.warning.set(message)
        self.progress.set(0.0)


__all__ = ["ApplicationState"]
