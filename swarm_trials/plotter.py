# Plotting after data collection
import matplotlib.pyplot as plt
import pandas as pd
import imageio
import numpy as np

def plotter():
    csv_path = '/home/swarm_lab/ros2_ws/src/crazyswarm2/swarm_trials/swarm_data/spring_simulation_log.csv'
    df = pd.read_csv(csv_path)
    print(df)

    fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True)

    # First row: position vs time
    axs[0, 0].plot(df['time'].to_numpy(), df['x'].to_numpy(), label='X Position')
    axs[0, 0].set_ylabel('X Position (m)')
    axs[0, 0].set_title('X Position vs Time')
    axs[0, 0].grid()

    axs[0, 1].plot(df['time'].to_numpy(), df['y'].to_numpy(), label='Y Position', color='orange')
    axs[0, 1].set_ylabel('Y Position (m)')
    axs[0, 1].set_title('Y Position vs Time')
    axs[0, 1].grid()

    # Second row: force vs time
    axs[1, 0].plot(df['time'].to_numpy(), df['force_x'].to_numpy(), label='X Force', color='green')
    axs[1, 0].set_ylabel('X Force (N)')
    axs[1, 0].set_xlabel('Time (s)')
    axs[1, 0].set_title('X Force vs Time')
    axs[1, 0].grid()

    axs[1, 1].plot(df['time'].to_numpy(), df['force_y'].to_numpy(), label='Y Force', color='red')
    axs[1, 1].set_ylabel('Y Force (N)')
    axs[1, 1].set_xlabel('Time (s)')
    axs[1, 1].set_title('Y Force vs Time')
    axs[1, 1].grid()

    plt.tight_layout()
    plt.savefig('/home/swarm_lab/ros2_ws/src/crazyswarm2/swarm_trials/swarm_data/spring_simulation_log.png', dpi=300)
    plt.show()

    # Create trajectory GIF
    frames = []
    N = len(df)
    fade_steps = 30  # Number of points to fade

    for i in range(fade_steps, N):
        fig, ax = plt.subplots(figsize=(6, 6))
        # Plot faded path
        x_np = df['x'].to_numpy()
        y_np = df['y'].to_numpy()
        for j in range(fade_steps):
            idx = i - fade_steps + j
            alpha = j / fade_steps
            ax.plot(x_np[idx:idx+2], y_np[idx:idx+2], color='blue', alpha=alpha, linewidth=2)
        # Plot current position
        ax.scatter(df['x'][i], df['y'][i], color='red', s=80, label='Current')
        ax.set_xlim(df['x'].min()-0.5, df['x'].max()+0.5)
        ax.set_ylim(df['y'].min()-0.5, df['y'].max()+0.5)
        ax.set_xlabel('X Position (m)')
        ax.set_ylabel('Y Position (m)')
        ax.set_title('Drone Trajectory')
        ax.legend()
        # Add time annotation
        ax.text(0.05, 0.95, f"Time: {df['time'][i]:.2f} s", transform=ax.transAxes,
                fontsize=14, color='black', verticalalignment='top', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
        plt.tight_layout()
        # Save frame to buffer
        fig.canvas.draw()
        image = np.frombuffer(fig.canvas.tostring_rgb(), dtype='uint8')
        image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        frames.append(image)
        plt.close(fig)

    # Save as GIF
    gif_path = '/home/swarm_lab/ros2_ws/src/crazyswarm2/swarm_trials/swarm_data/spring_simulation_log.gif'
    imageio.mimsave(gif_path, frames, duration=0.05)
    print(f"Trajectory GIF saved to {gif_path}")

if __name__ == "__main__":
    plotter()